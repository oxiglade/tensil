use super::*;
use crate::Scan;

const SCAN_PTX: &CStr = ptx(concat!(include_str!("scan.ptx"), "\0"));
static SCAN_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
pub(super) const RMS_WIDTH: u32 = 1536;
static RMS: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
const RMS_PTX: &CStr = ptx(concat!(include_str!("rms.ptx"), "\0"));

#[cfg(all(test, tensil_cubecl))]
thread_local!(pub(super) static STOCK_SCAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

#[cfg(tensil_cubecl)]
fn stock() -> bool {
    #[cfg(test)]
    return STOCK_SCAN.get();
    #[cfg(not(test))]
    !select::EXPERIMENT
}

// The row_scan kernel for a plan of `mode` and `op`: generated where it serves them, else stock.
#[cfg_attr(not(tensil_cubecl), allow(unused_variables))]
fn row_scan(mode: u32, op: u32, reverse: bool) -> Result<Arc<BatchKernel>> {
    #[cfg(tensil_cubecl)]
    if !stock() && generated::serves(mode, op) {
        return super::nvrtc::load(&generated::source(mode, op, reverse)?, c"row_scan");
    }
    BatchKernel::get(&SCAN_KERNEL, SCAN_PTX, c"row_scan")
}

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
            kernel: row_scan(inclusive.into(), op.opcode(), reverse)?,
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
            kernel: row_scan(2, op, false)?,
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
            kernel: row_scan(3, 0, descending)?,
            rms: None,
            width,
            op: 0,
            reverse: descending,
            mode: 3,
            group_width: 0,
            eps: 0.,
        })
    }

    pub(crate) fn normalize(
        columns: crate::Dim,
        group_width: u32,
        kind: u32,
        eps: f32,
    ) -> Result<Self> {
        let width = columns.max() as u32;
        if width == 0
            || group_width == 0
            || !width.is_multiple_of(group_width)
            || kind > 2
            || !eps.is_finite()
            || eps <= 0.
        {
            return Err(Error::Invalid("invalid CUDA row normalization"));
        }
        let tree = kind == 0
            && group_width == width
            && (columns.min()..=columns.max()).contains(&(RMS_WIDTH as usize));
        Ok(Self {
            kernel: row_scan(4, kind, false)?,
            rms: match tree {
                false => None,
                #[cfg(tensil_cubecl)]
                true if !stock() => {
                    let (source, shared) = super::rms::source(eps)?;
                    Some((super::nvrtc::load(&source, c"treerms")?, shared))
                }
                true => Some((BatchKernel::get(&RMS, RMS_PTX, c"treerms")?, 0)),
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
            kernel: row_scan(if count { 6 } else { 5 }, 0, false)?,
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
        if let (RMS_WIDTH, Some((kernel, shared))) = (width, &self.rms) {
            #[cfg(all(test, tensil_cubecl))]
            super::rms::TREE_SHARED.set(Some(*shared));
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

#[cfg(tensil_cubecl)]
mod generated {
    use crate::{Error, Result};
    use cubecl_core::{self as cubecl, prelude::*, Compiler};
    use cubecl_cpp::{shared::CppCompiler, target::Cuda};
    use std::ffi::CString;

    // Whether the generated row_scan serves `mode` and `op`: scans, the float reductions and normalization.
    pub(super) fn serves(mode: u32, op: u32) -> bool {
        match mode {
            0 | 1 => op <= 4,
            2 => op <= 13,
            3 | 5 | 6 => true,
            4 => op <= 2,
            _ => false,
        }
    }

    // The stock `scan_combine`.
    #[cube(no_debug_symbols)]
    fn combine(a: f32, b: f32, #[comptime] op: u32) -> f32 {
        if comptime![op == 0] {
            a + b
        } else if comptime![op == 1] {
            a * b
        } else if comptime![op == 2] {
            select(b.is_nan() || b < a, b, a)
        } else if comptime![op == 3] {
            select(a.is_nan() || a > b, a, b)
        } else {
            let low = f32::reinterpret(0xff800000u32);
            let same = a + f32::reinterpret(0x3f317218u32);
            let tail = f32::max(a, b) + f32::log1p(f32::exp(-f32::abs(a - b)));
            select(
                a == low,
                b,
                select(
                    b == low,
                    a,
                    select(
                        a.is_nan(),
                        a,
                        select(b.is_nan(), b, select(a == b, same, tail)),
                    ),
                ),
            )
        }
    }

    // The stock `centered_mean`: a compensated f64 sum of n values from `base`, divided by n.
    #[cube(no_debug_symbols)]
    fn centered_mean(x: &[f32], base: u64, n: u32) -> f64 {
        let mut sum = 0.0f64;
        let mut low = 0.0f64;
        for i in 0..n {
            let v = f64::cast_from(x[(base + u64::cast_from(i)) as usize]);
            let next = sum + v;
            low += select(
                f64::abs(sum) >= f64::abs(v),
                (sum - next) + v,
                (v - next) + sum,
            );
            sum = next;
        }
        (sum + low) / f64::cast_from(n)
    }

    #[cube(no_debug_symbols)]
    fn squares(x: &[f32], base: u64, n: u32, mean: f64) -> f64 {
        let mut squares = 0.0f64;
        for i in 0..n {
            let v = f64::cast_from(x[(base + u64::cast_from(i)) as usize]) - mean;
            squares += v * v;
        }
        squares
    }

    // The stock `order_before`: NaNs last, then by value, ties by index.
    #[cube(no_debug_symbols)]
    fn before(x: &[f32], base: u64, i: u32, j: u32, #[comptime] descending: bool) -> bool {
        let a = x[(base + u64::cast_from(i)) as usize];
        let b = x[(base + u64::cast_from(j)) as usize];
        let (an, bn) = (a.is_nan(), b.is_nan());
        let by_value = if comptime![descending] { a > b } else { a < b };
        select(an != bn, !an, select(!an && a != b, by_value, i < j))
    }

    // The stock `order_sift` over the indices at `base`.
    #[cube(no_debug_symbols)]
    fn sift(
        x: &[f32],
        idx: &mut [u32],
        base: u64,
        root: u64,
        size: u64,
        #[comptime] descending: bool,
    ) {
        let mut root = root;
        let value = idx[(base + root) as usize];
        let mut child = 2 * root + 1;
        let mut done = false;
        while !done && child < size {
            // Nested, because CubeCL evaluates both sides of `&&` and idx[child + 1] may lie past the row.
            if child + 1 < size {
                let (l, r) = (
                    idx[(base + child) as usize],
                    idx[(base + child + 1) as usize],
                );
                if before(x, base, l, r, descending) {
                    child += 1;
                }
            }
            if before(x, base, value, idx[(base + child) as usize], descending) {
                idx[(base + root) as usize] = idx[(base + child) as usize];
                root = child;
                child = 2 * root + 1;
            } else {
                done = true;
            }
        }
        idx[(base + root) as usize] = value;
    }

    // Mode 3, the stock heap sort of each row's indices.
    #[cube(no_debug_symbols)]
    fn argsort(x: &[f32], idx: &mut [u32], rows: u32, width: u32, #[comptime] descending: bool) {
        let row = u64::cast_from(CUBE_POS_X) * 128 + u64::cast_from(UNIT_POS_X);
        if row < u64::cast_from(rows) && width != 0 {
            let base = row * u64::cast_from(width);
            let w = u64::cast_from(width);
            for i in 0..width {
                idx[(base + u64::cast_from(i)) as usize] = i;
            }
            let mut i = w / 2;
            while i > 0 {
                sift(x, idx, base, i - 1, w, descending);
                i -= 1;
            }
            let mut end = w - 1;
            while end > 0 {
                let (first, last) = (idx[base as usize], idx[(base + end) as usize]);
                idx[(base + end) as usize] = first;
                idx[base as usize] = last;
                sift(x, idx, base, 0, end, descending);
                end -= 1;
            }
        }
    }

    // Mode 5, the stock run-length unique: the first `group_width` distinct runs, padded with `eps`. A row
    // of width 0 still writes its padding.
    #[cube(no_debug_symbols)]
    fn unique(x: &[f32], y: &mut [f32], rows: u32, width: u32, group_width: u32, eps: f32) {
        let row = u64::cast_from(CUBE_POS_X) * 128 + u64::cast_from(UNIT_POS_X);
        if row < u64::cast_from(rows) {
            let base = row * u64::cast_from(width);
            let out = row * u64::cast_from(group_width);
            let mut n = 0u32;
            let mut prev = 0.0f32;
            let mut i = 0u32;
            while i < width && n < group_width {
                let value = x[(base + u64::cast_from(i)) as usize];
                if i == 0 || value != prev {
                    y[(out + u64::cast_from(n)) as usize] = value;
                    n += 1;
                }
                prev = value;
                i += 1;
            }
            while n < group_width {
                y[(out + u64::cast_from(n)) as usize] = eps;
                n += 1;
            }
        }
    }

    // Mode 6, the stock count of distinct runs.
    #[cube(no_debug_symbols)]
    fn unique_count(x: &[f32], counts: &mut [u32], rows: u32, width: u32) {
        let row = u64::cast_from(CUBE_POS_X) * 128 + u64::cast_from(UNIT_POS_X);
        if row < u64::cast_from(rows) {
            let base = row * u64::cast_from(width);
            let mut n = 0u32;
            let mut prev = 0.0f32;
            for i in 0..width {
                let value = x[(base + u64::cast_from(i)) as usize];
                if i == 0 || value != prev {
                    n += 1;
                }
                prev = value;
            }
            counts[row as usize] = n;
        }
    }

    // Mode 2 ops 6, 7 and 12, the stock argmin, argmax and nonzero count, each a u32 per row.
    #[cube(no_debug_symbols)]
    fn index_reduce(x: &[f32], y: &mut [u32], rows: u32, width: u32, #[comptime] op: u32) {
        let row = u64::cast_from(CUBE_POS_X) * 128 + u64::cast_from(UNIT_POS_X);
        if row < u64::cast_from(rows) && width != 0 {
            let base = row * u64::cast_from(width);
            if comptime![op == 12] {
                let mut n = 0u32;
                for i in 0..width {
                    let bits = u32::reinterpret(x[(base + u64::cast_from(i)) as usize]);
                    n += select((bits & 0x7fffffff) != 0, 1u32, 0u32);
                }
                y[row as usize] = n;
            } else {
                let mut best = 0u32;
                let mut a = x[base as usize];
                let mut i = 1u32;
                while i < width && !a.is_nan() {
                    let b = x[(base + u64::cast_from(i)) as usize];
                    let better = if comptime![op == 6] { b < a } else { b > a };
                    if b.is_nan() || better {
                        best = i;
                        a = b;
                    }
                    i += 1;
                }
                y[row as usize] = best;
            }
        }
    }

    // Mode 2 ops 8 and 9, the stock all and any over a row of bytes.
    #[cube(no_debug_symbols)]
    fn all_any(x: &[u8], y: &mut [u8], rows: u32, width: u32, #[comptime] all: bool) {
        let row = u64::cast_from(CUBE_POS_X) * 128 + u64::cast_from(UNIT_POS_X);
        if row < u64::cast_from(rows) && width != 0 {
            let base = row * u64::cast_from(width);
            let mut acc = false;
            if comptime![all] {
                acc = true;
            }
            for i in 0..width {
                let value = x[(base + u64::cast_from(i)) as usize] != 0;
                acc = if comptime![all] {
                    acc && value
                } else {
                    acc || value
                };
            }
            y[row as usize] = u8::cast_from(select(acc, 1u32, 0u32));
        }
    }

    // The stock `row_scan` for one mode and op, one row per thread in blocks of 128. It keeps the stock
    // parameters, so the launch is unchanged: the op, direction and mode arguments are baked in.
    #[cube(no_debug_symbols)]
    #[allow(clippy::too_many_arguments)]
    fn row_scan(
        x: &[f32],
        y: &mut [f32],
        rows: u32,
        width: u32,
        group_width: u32,
        eps: f32,
        #[comptime] mode: u32,
        #[comptime] op: u32,
        #[comptime] reverse: bool,
        #[comptime] init: u32,
    ) {
        let row = u64::cast_from(CUBE_POS_X) * 128 + u64::cast_from(UNIT_POS_X);
        if row < u64::cast_from(rows) && width != 0 {
            let base = row * u64::cast_from(width);
            if comptime![mode == 4] {
                let mut start = base;
                while start < base + u64::cast_from(width) {
                    let mut mean = 0.0f64;
                    if comptime![op == 1] {
                        mean = centered_mean(x, start, group_width);
                    }
                    let squares = squares(x, start, group_width, mean);
                    let e = f64::cast_from(eps);
                    let denom = if comptime![op == 2] {
                        let d = f64::sqrt(squares);
                        select(d < e, e, d)
                    } else {
                        f64::sqrt(squares / f64::cast_from(group_width) + e)
                    };
                    for i in 0..group_width {
                        let at = (start + u64::cast_from(i)) as usize;
                        y[at] = f32::cast_from((f64::cast_from(x[at]) - mean) / denom);
                    }
                    start += u64::cast_from(group_width);
                }
            } else if comptime![mode == 2 && op == 13] {
                let last = x[(base + u64::cast_from(width - 1)) as usize];
                let mid = x[(base + u64::cast_from(width / 2)) as usize];
                if last.is_nan() {
                    y[row as usize] = last;
                } else if width & 1 != 0 {
                    y[row as usize] = mid;
                } else {
                    let low = f64::cast_from(x[(base + u64::cast_from(width / 2 - 1)) as usize]);
                    y[row as usize] = f32::cast_from((low + f64::cast_from(mid)) * 0.5);
                }
            } else if comptime![mode == 2 && (op == 10 || op == 11)] {
                let mean = centered_mean(x, base, width);
                let variance = squares(x, base, width, mean) / f64::cast_from(width);
                y[row as usize] = f32::cast_from(if comptime![op == 11] {
                    f64::sqrt(variance)
                } else {
                    variance
                });
            } else if comptime![mode == 2] {
                let first = comptime![(2..=4).contains(&op)];
                let mut acc = if comptime![first] {
                    x[base as usize]
                } else {
                    f32::reinterpret(init)
                };
                let start = if comptime![first] { 1u32 } else { 0u32 };
                for i in start..width {
                    acc = combine(
                        acc,
                        x[(base + u64::cast_from(i)) as usize],
                        comptime![if op == 5 { 0 } else { op }],
                    );
                }
                y[row as usize] = if comptime![op == 5] {
                    acc / f32::cast_from(width)
                } else {
                    acc
                };
            } else {
                let mut acc = f32::reinterpret(init);
                for i in 0..width {
                    let at =
                        base + u64::cast_from(if comptime![reverse] { width - 1 - i } else { i });
                    let value = x[at as usize];
                    let prev = acc;
                    acc = if comptime![mode == 1] {
                        select(i == 0, value, combine(acc, value, op))
                    } else {
                        combine(acc, value, op)
                    };
                    y[at as usize] = if comptime![mode == 1] { acc } else { prev };
                }
            }
        }
    }

    pub(super) fn source(mode: u32, op: u32, reverse: bool) -> Result<CString> {
        #[cfg(test)]
        LOWERED.set(LOWERED.get() + 1);
        // The starting value of a scan or of a sum, product or mean: 0, 1, +inf or -inf as bits.
        let init = match op {
            0 | 5 => 0,
            1 => 0x3f800000,
            2 => 0x7f800000,
            _ => 0xff800000,
        };
        let b = KernelBuilder::new(
            KernelSettings::new(
                CubeDim::new_1d(128).into(),
                ExecutionMode::Unchecked,
                AddressType::U64,
            )
            .no_contraction()
            .no_debug_info()
            .kernel_name("row_scan"),
        );
        let s = &b.scope;
        macro_rules! buffer {
            ($ty:ty, $slot:literal) => {
                slice::from_raw_parts::<$ty>(
                    s,
                    s.global($slot, None, <$ty>::__expand_as_type(s)),
                    0usize.into_expand(s),
                    usize::MAX.into_expand(s),
                )
            };
        }
        use cubecl::ir::FuncOpExt;
        let arg = |ty| {
            let id = s.state().entry_func.push_argument(s.ctx(), ty);
            s.kernel_arg(id)
        };
        // After the two buffers: rows, width, op, reverse, mode, group_width, eps, the stock order.
        macro_rules! scalars {
            () => {{
                let u = u32::__expand_as_type(s);
                let (rows, width) = (arg(u), arg(u));
                let _ = (arg(u), arg(u), arg(u));
                let group_width = arg(u);
                let eps = arg(f32::__expand_as_type(s));
                (rows.into(), width.into(), group_width.into(), eps.into())
            }};
        }
        match (mode, op) {
            (3, _) => {
                let (x, mut y) = (buffer!(f32, 0), buffer!(u32, 1));
                let (rows, width, _, _): (_, _, NativeExpand<u32>, NativeExpand<f32>) = scalars!();
                argsort::expand(s, &x, &mut y, rows, width, reverse);
            }
            (5, _) => {
                let (x, mut y) = (buffer!(f32, 0), buffer!(f32, 1));
                let (rows, width, group_width, eps) = scalars!();
                unique::expand(s, &x, &mut y, rows, width, group_width, eps);
            }
            (6, _) => {
                let (x, mut y) = (buffer!(f32, 0), buffer!(u32, 1));
                let (rows, width, _, _): (_, _, NativeExpand<u32>, NativeExpand<f32>) = scalars!();
                unique_count::expand(s, &x, &mut y, rows, width);
            }
            (2, 6 | 7 | 12) => {
                let (x, mut y) = (buffer!(f32, 0), buffer!(u32, 1));
                let (rows, width, _, _): (_, _, NativeExpand<u32>, NativeExpand<f32>) = scalars!();
                index_reduce::expand(s, &x, &mut y, rows, width, op);
            }
            (2, 8 | 9) => {
                let (x, mut y) = (buffer!(u8, 0), buffer!(u8, 1));
                let (rows, width, _, _): (_, _, NativeExpand<u32>, NativeExpand<f32>) = scalars!();
                all_any::expand(s, &x, &mut y, rows, width, op == 8);
            }
            _ => {
                let (x, mut y) = (buffer!(f32, 0), buffer!(f32, 1));
                let (rows, width, group_width, eps) = scalars!();
                row_scan::expand(
                    s,
                    &x,
                    &mut y,
                    rows,
                    width,
                    group_width,
                    eps,
                    mode,
                    op,
                    reverse,
                    init,
                );
            }
        }
        let kernel = CppCompiler::<Cuda>::default()
            .compile(b.build(), &Default::default())
            .map_err(|_| Error::Device("could not lower CUDA row_scan"))?;
        CString::new(kernel.source).map_err(|_| Error::Invalid("invalid CUDA row_scan source"))
    }

    // Every mode and op the plans generate lowers, so CI sees a lowering failure before a device does.
    #[cfg(test)]
    #[test]
    fn every_served_row_scan_lowers() -> Result<()> {
        for mode in 0..=6 {
            for op in 0..=13 {
                if serves(mode, op) && (op == 0 || !matches!(mode, 3 | 5 | 6)) {
                    for reverse in [false, true] {
                        source(mode, op, reverse)?;
                    }
                }
            }
        }
        Ok(())
    }

    // Every row_scan mode, generated against stock in the same process, bit for bit, over rows of specials,
    // subnormals, ties, huge values and near-constant runs: scans, reductions, argsort, unique and
    // normalization.
    #[cfg(test)]
    #[test]
    #[ignore = "requires CUDA and a Pascal-capable NVRTC"]
    fn generated_row_scan_matches_the_stock_kernel() -> Result<()> {
        use super::STOCK_SCAN;
        use crate::{
            Device, Dim, Input, Norm, Outputs, Reduce, RowInput, RowProgram, Scan::*, ScanMode::*,
            Tensor,
        };
        const W: usize = 37;
        let device = Device::Cuda;
        let special = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.,
            0.,
            1e-40,
            -3e-41,
            3e-20,
            1e30,
            -1e30,
        ];
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut data = Vec::new();
        for r in 0..8 {
            for i in 0..W {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = (seed >> 40) as f32 / (1u64 << 24) as f32;
                data.push(match r {
                    0 => special[i % special.len()],
                    1 => f32::from_bits((seed >> 32) as u32 & 0x80ffffff),
                    2 => 16777216. + (seed % 7) as f32,
                    3 => (u - 0.5) * 1e-38,
                    4 if i == 20 => f32::NAN,
                    4 => (u - 0.5) * 8.,
                    5 => 3.3 + u * 1e-6,
                    6 => 3e38 * (u + 0.1),
                    _ => 1e4 + u * 1e-2,
                });
            }
        }
        let lowered = |stock: bool, f: &mut dyn FnMut() -> Result<Vec<u32>>| -> Result<Vec<u32>> {
            STOCK_SCAN.set(stock);
            let before = LOWERED.get();
            let got = f();
            STOCK_SCAN.set(false);
            assert_eq!(LOWERED.get() > before, !stock);
            got
        };
        let x = Input::new((Dim::dynamic(1..=8)?, W))?;
        for mode in [
            ForwardInclusive,
            ForwardExclusive,
            ReverseInclusive,
            ReverseExclusive,
        ] {
            for op in [Sum, Product, Minimum, Maximum, LogAddExp] {
                let mut runs = Vec::new();
                for stock in [true, false] {
                    runs.push(lowered(stock, &mut || {
                        let mut ws = device.workspace()?;
                        let mut outputs = Outputs::new();
                        let y = outputs.request(&Tensor::input(&x).scan(1, op, mode)?);
                        let plan = outputs.prepare(&mut ws)?;
                        let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
                        let mut got = Vec::new();
                        for n in [8, 1, 5] {
                            xb.fill([n, W], |i| data[i + W * (8 - n)])?;
                            yb.poison(if stock { 0xa5 } else { 0x5a })?;
                            plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                            got.extend(yb.read()?.iter().map(|v| v.to_bits()));
                        }
                        Ok(got)
                    })?);
                }
                assert_eq!(runs[0], runs[1], "{op:?} {mode:?}");
            }
        }
        let slot = RowInput::matrix(1..=8, W)?;
        let mut xs = device.reserve_io(8 * W)?;
        xs.fill(8 * W, |i| data[i])?;
        for op in [
            Reduce::Sum,
            Reduce::Product,
            Reduce::Minimum,
            Reduce::Maximum,
            Reduce::LogSumExp,
            Reduce::Mean,
            Reduce::Variance,
            Reduce::StdDev,
        ] {
            let mut runs = Vec::new();
            for stock in [true, false] {
                runs.push(lowered(stock, &mut || {
                    let mut ws = device.workspace()?;
                    let plan = RowProgram::new(&slot)?
                        .reduce(op)
                        .prepare(&mut ws, usize::MAX)?;
                    let mut y = device.reserve_io::<f32>(8)?;
                    y.poison(if stock { 0xa5 } else { 0x5a })?;
                    plan.run_into(&mut ws, &xs, &mut y)?;
                    Ok(y.read()?.iter().map(|v| v.to_bits()).collect())
                })?);
            }
            assert_eq!(runs[0], runs[1], "{op:?}");
        }
        let row = || RowProgram::new(&slot);
        for name in ["argmin", "argmax", "count"] {
            let mut runs = Vec::new();
            for stock in [true, false] {
                runs.push(lowered(stock, &mut || {
                    let mut ws = device.workspace()?;
                    let program = match name {
                        "argmin" => row()?.argmin(),
                        "argmax" => row()?.argmax(),
                        _ => row()?.count_nonzero(),
                    };
                    let plan = program.prepare(&mut ws, usize::MAX)?;
                    let mut y = device.reserve_io::<u32>(8)?;
                    y.poison(if stock { 0xa5 } else { 0x5a })?;
                    plan.run_into(&mut ws, &xs, &mut y)?;
                    Ok(y.read()?.to_vec())
                })?);
            }
            assert_eq!(runs[0], runs[1], "{name}");
        }
        let mut runs = Vec::new();
        for stock in [true, false] {
            runs.push(lowered(stock, &mut || {
                let mut ws = device.workspace()?;
                let plan = row()?.median()?.prepare(&mut ws, usize::MAX)?;
                let mut y = device.reserve_io::<f32>(8)?;
                y.poison(if stock { 0xa5 } else { 0x5a })?;
                plan.run_into(&mut ws, &xs, &mut y)?;
                Ok(y.read()?.iter().map(|v| v.to_bits()).collect())
            })?);
        }
        assert_eq!(runs[0], runs[1], "median");
        let mut masks = device.reserve_io(8 * W)?;
        masks.fill(8 * W, |i| match i / W {
            2 => 1u8,
            5 => 0,
            _ => data[i].to_bits() as u8 & 3,
        })?;
        for all in [true, false] {
            let mut runs = Vec::new();
            for stock in [true, false] {
                runs.push(lowered(stock, &mut || {
                    let mut ws = device.workspace()?;
                    let mask = RowProgram::<u8>::typed(&slot)?;
                    let plan = if all { mask.all() } else { mask.any() }.prepare(&mut ws, 0)?;
                    let mut y = device.reserve_io::<u8>(8)?;
                    y.poison(if stock { 0xa5 } else { 0x5a })?;
                    plan.run_into(&mut ws, &masks, &mut y)?;
                    Ok(y.read()?.iter().map(|&v| v.into()).collect())
                })?);
            }
            assert_eq!(runs[0], runs[1], "all {all}");
        }
        for descending in [false, true] {
            let mut runs = Vec::new();
            for stock in [true, false] {
                runs.push(lowered(stock, &mut || {
                    let mut ws = device.workspace()?;
                    let mut outputs = Outputs::new();
                    let y = outputs.request(&Tensor::input(&x).argsort(1, descending)?);
                    let plan = outputs.prepare(&mut ws)?;
                    let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
                    let mut got = Vec::new();
                    for n in [8, 1, 5] {
                        xb.fill([n, W], |i| data[i + W * (8 - n)])?;
                        yb.poison(if stock { 0xa5 } else { 0x5a })?;
                        plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                        got.extend(yb.read()?.iter().copied());
                    }
                    Ok(got)
                })?);
            }
            assert_eq!(runs[0], runs[1], "argsort descending {descending}");
        }
        // Runs of repeats, with NaNs, signed zeros and a row of one value.
        let mut dup = device.reserve_io(8 * W)?;
        dup.fill(8 * W, |i| match i / W {
            7 => 2.5,
            _ => [f32::NAN, 0., -0., 1., 1., 3e-41, 3e-41, 7.][(i * 5 / 7 + i / W) % 8],
        })?;
        for capacity in [3, W, 40] {
            let mut runs = Vec::new();
            for stock in [true, false] {
                runs.push(lowered(stock, &mut || {
                    let mut ws = device.workspace()?;
                    let (values, count) = row()?.unique(capacity, 9.5)?;
                    let (values, count) = (
                        values.prepare(&mut ws, usize::MAX)?,
                        count.prepare(&mut ws, usize::MAX)?,
                    );
                    let mut y = device.reserve_io::<f32>(8 * capacity)?;
                    y.poison(if stock { 0xa5 } else { 0x5a })?;
                    values.run_into(&mut ws, &dup, &mut y)?;
                    let mut n = device.reserve_io::<u32>(8)?;
                    n.poison(if stock { 0xa5 } else { 0x5a })?;
                    count.run_into(&mut ws, &dup, &mut n)?;
                    let mut got: Vec<u32> = y.read()?.iter().map(|v| v.to_bits()).collect();
                    got.extend(n.read()?.iter().copied());
                    Ok(got)
                })?);
            }
            assert_eq!(runs[0], runs[1], "unique {capacity}");
        }
        let groups = RowInput::matrix(1..=8, 36)?;
        let mut xg = device.reserve_io(8 * 36)?;
        xg.fill(8 * 36, |i| data[i + i / 36])?;
        for kind in [Norm::Rms, Norm::Centered, Norm::L2] {
            for group in [3, 12, 36] {
                for eps in [1e-5, 1e-41, 1e30] {
                    let mut runs = Vec::new();
                    for stock in [true, false] {
                        runs.push(lowered(stock, &mut || {
                            let mut ws = device.workspace()?;
                            let plan = RowProgram::new(&groups)?
                                .normalize(kind, group, eps)?
                                .prepare(&mut ws, usize::MAX)?;
                            let mut y = device.reserve_io::<f32>(8 * 36)?;
                            y.poison(if stock { 0xa5 } else { 0x5a })?;
                            plan.run_into(&mut ws, &xg, &mut y)?;
                            Ok(y.read()?.iter().map(|v| v.to_bits()).collect())
                        })?);
                    }
                    assert_eq!(runs[0], runs[1], "{kind:?} group {group} eps {eps}");
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    thread_local!(pub(super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
}
