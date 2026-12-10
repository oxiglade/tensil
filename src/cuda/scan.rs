use super::*;
use crate::Scan;

const SCAN_PTX: &CStr = ptx(concat!(include_str!("scan.ptx"), "\0"));
static SCAN_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
static RMS: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
const RMS_PTX: &CStr = ptx(concat!(include_str!("rms.ptx"), "\0"));

#[cfg(all(test, tensil_cubecl))]
thread_local!(pub(super) static STOCK_SCAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

#[cfg(tensil_cubecl)]
fn stock() -> bool {
    #[cfg(test)]
    return STOCK_SCAN.get();
    #[cfg(not(test))]
    false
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
        #[cfg(tensil_cubecl)]
        let stock = stock();
        Ok(Self {
            kernel: row_scan(4, kind, false)?,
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
            2 => op <= 5 || op == 10 || op == 11,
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
        let buffer = |slot| {
            slice::from_raw_parts::<f32>(
                s,
                s.global(slot, None, f32::__expand_as_type(s)),
                0usize.into_expand(s),
                usize::MAX.into_expand(s),
            )
        };
        let (x, mut y) = (buffer(0), buffer(1));
        use cubecl::ir::FuncOpExt;
        let arg = |ty| {
            let id = s.state().entry_func.push_argument(s.ctx(), ty);
            s.kernel_arg(id)
        };
        let u32_ty = u32::__expand_as_type(s);
        // rows, width, op, reverse, mode, group_width, eps: the stock order.
        let rows = arg(u32_ty);
        let width = arg(u32_ty);
        let _op = arg(u32_ty);
        let _reverse = arg(u32_ty);
        let _mode = arg(u32_ty);
        let group_width = arg(u32_ty);
        let eps = arg(f32::__expand_as_type(s));
        row_scan::expand(
            s,
            &x,
            &mut y,
            rows.into(),
            width.into(),
            group_width.into(),
            eps.into(),
            mode,
            op,
            reverse,
            init,
        );
        let kernel = CppCompiler::<Cuda>::default()
            .compile(b.build(), &Default::default())
            .map_err(|_| Error::Device("could not lower CUDA row_scan"))?;
        CString::new(kernel.source).map_err(|_| Error::Invalid("invalid CUDA row_scan source"))
    }

    // Scans, float reductions and normalization, generated against stock `row_scan` in the same process,
    // bit for bit, over rows of specials, subnormals, ties, huge values and near-constant runs.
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
            assert_eq!(LOWERED.get() - before, u32::from(!stock));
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
                    plan.run_into(&mut ws, &xs, &mut y)?;
                    Ok(y.read()?.iter().map(|v| v.to_bits()).collect())
                })?);
            }
            assert_eq!(runs[0], runs[1], "{op:?}");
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
