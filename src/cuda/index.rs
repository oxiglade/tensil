use super::*;
use crate::rows::IndexSpec;

const INDEX_PTX: &CStr = ptx(concat!(include_str!("index.ptx"), "\0"));
static INDEX_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

#[cfg(all(test, tensil_cubecl))]
thread_local!(static STOCK_INDEX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

pub(crate) struct IndexPlan {
    kernel: Arc<BatchKernel>,
    spec: IndexSpec,
    // The generated kernel bakes the spec in and takes the rows and the live width in its place.
    generated: bool,
}

impl IndexPlan {
    pub(crate) fn new(spec: IndexSpec) -> Result<Self> {
        if spec.op > 15
            || !matches!(spec.size, 1 | 2 | 4)
            || (!matches!(spec.op, 0 | 14) && spec.size != 4)
        {
            return Err(Error::Invalid("invalid CUDA row index operation"));
        }
        #[cfg(all(test, tensil_cubecl))]
        let stock = STOCK_INDEX.get();
        #[cfg(all(not(test), tensil_cubecl))]
        let stock = !select::OPT_IN;
        #[cfg(tensil_cubecl)]
        if !stock {
            return Ok(Self {
                kernel: super::nvrtc::load(&generated::source(spec)?, c"row_index")?,
                spec,
                generated: true,
            });
        }
        Ok(Self {
            kernel: BatchKernel::get(&INDEX_KERNEL, INDEX_PTX, c"row_index")?,
            spec,
            generated: false,
        })
    }

    // Requires the workspace context current and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue<'a>(
        &self,
        ws: &Workspace,
        input: &Allocation,
        output: &mut Allocation,
        run: &crate::rows::RunSize,
        resolve: impl Fn(u32) -> Option<&'a Allocation>,
        status: DevPtr,
    ) -> Result<()> {
        let rows = run.rows;
        if rows == 0 {
            return Ok(());
        }
        let mut spec = self.spec;
        if spec.op == 15 {
            spec.width = run.width;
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
        } = spec;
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
        let out_width = self.spec.output_width() as u64;
        if !fits(input, u64::from(rows) * u64::from(width), size)
            || !fits(output, u64::from(rows) * out_width, size)
        {
            return Err(Error::Invalid("CUDA row index exceeds allocation"));
        }
        let mut pointers = [
            input.ptr,
            output.ptr,
            match op {
                15 => arg(b, width, width, 1)?,
                8 => arg(b, br, width, 1)?,
                0..=7 | 14 => arg(b, br, count, 4)?,
                _ => 0,
            },
            if matches!(op, 0 | 6 | 7 | 14 | 15) {
                0
            } else {
                arg(c, cr, count, 4)?
            },
            status,
        ];
        let mut rows_arg = rows;
        let mut width_arg = width;
        let [x, y, indices, updates, status] = pointers.each_mut().map(|v| ptr::from_mut(v).cast());
        let mut params = [
            x,
            y,
            indices,
            updates,
            status,
            ptr::from_mut(&mut rows_arg).cast(),
            if self.generated {
                ptr::from_mut(&mut width_arg).cast()
            } else {
                ptr::from_mut(&mut spec).cast()
            },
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

// Every op and element size the plan accepts lowers, so CI sees a lowering failure before a device does.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn every_index_op_lowers() -> Result<()> {
    for op in 0..=15 {
        for &size in if matches!(op, 0 | 14) {
            &[1, 2, 4][..]
        } else {
            &[4][..]
        } {
            let spec = crate::rows::IndexSpec {
                op,
                width: 9,
                count: 3,
                b: 2,
                c: 3,
                br: 1,
                cr: 1,
                size,
                start: 1,
                step: 2,
            };
            generated::source(spec)?;
        }
    }
    Ok(())
}

// Gathers, scatters, slice and masked updates, searches and the masked argmax, generated against stock
// `row_index` in the same process, bit for bit, with in-range and out-of-range indices.
#[cfg(all(test, tensil_cubecl))]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_indexing_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, RowInput, RowProgram, Scatter, Tensor};
    let device = Device::Cuda;
    let values = [
        f32::NAN,
        0.,
        -0.,
        1e-40,
        -1e-40,
        2.,
        2.,
        -3.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        7.5,
        1e30,
    ];
    let xslot = RowInput::matrix(1..=4, 9)?;
    let j = RowInput::matrix(1..=4, 5)?;
    let v = RowInput::matrix(1..=4, 5)?;
    let m = RowInput::matrix(1..=4, 9)?;
    let mut x = device.reserve_io(36)?;
    x.fill(36, |i| values[(i * 5 + i / 9) % values.len()])?;
    let mut good = device.reserve_io(20)?;
    good.fill(20, |i| [3u32, 0, 7, 3, 5][i % 5] ^ ((i as u32 / 5) & 1))?;
    let mut bad = device.reserve_io(20)?;
    bad.fill(20, |i| if i == 13 { 9 } else { (i % 9) as u32 })?;
    let mut updates = device.reserve_io(20)?;
    updates.fill(20, |i| {
        values[(i * 7 + 3) % values.len()] * if i % 3 == 0 { -1. } else { 0.5 }
    })?;
    let mut masks = device.reserve_io(36)?;
    masks.fill(36, |i| u8::from(i % 4 == 1 || i % 7 == 0))?;
    // Every good ID is inside the width; the bad IDs hold one out-of-range ID, which must fail the run.
    let mut valid;
    macro_rules! case {
        ($what:expr, $prog:expr, [$($b:expr),*], $out:ty, $key:expr) => {{
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_INDEX.set(stock);
                super::scan::STOCK_SCAN.set(stock);
                let mut ws = device.workspace()?;
                let plan = (|| -> Result<_> { $prog?.prepare(&mut ws, usize::MAX) })();
                STOCK_INDEX.set(false);
                super::scan::STOCK_SCAN.set(false);
                let plan = plan?;
                let mut y = device.reserve_io::<$out>(36)?;
                y.poison(if stock { 0xa5 } else { 0x5a })?;
                let run = plan.run_bound_into(&mut ws, [$($b),*], &mut y);
                runs.push(run.and_then(|()| Ok(y.read()?.iter().map($key).collect::<Vec<u32>>())));
            }
            assert_eq!(runs[0], runs[1], "{}", $what);
            if valid {
                assert!(runs[0].is_ok(), "{}: {:?}", $what, runs[0]);
            } else {
                assert_eq!(runs[0].as_ref().err(), Some(&crate::rows::CHECKED_INDEX_ERROR), "{}", $what);
            }
        }};
    }
    let row = || RowProgram::new(&xslot);
    let f = |v: &f32| v.to_bits();
    for (ids, ok) in [(&good, true), (&bad, false)] {
        valid = ok;
        let b = [xslot.bind_arg(&x), j.bind_arg(ids)];
        case!("gather f32", row()?.take_along(&j), [b[0], b[1]], f32, f);
        case!(
            "gather u16",
            row()?.cast::<u16>().take_along(&j),
            [b[0], b[1]],
            u16,
            |&v: &u16| v.into()
        );
        case!(
            "gather u8",
            row()?.cast::<u8>().take_along(&j),
            [b[0], b[1]],
            u8,
            |&v: &u8| v.into()
        );
        for op in [
            Scatter::Replace,
            Scatter::Add,
            Scatter::Product,
            Scatter::Minimum,
            Scatter::Maximum,
        ] {
            let three = [b[0], b[1], v.bind_arg(&updates)];
            case!(
                format!("scatter {op:?}"),
                row()?.scatter(op, &j, &v),
                [three[0], three[1], three[2]],
                f32,
                f
            );
        }
    }
    valid = true;
    let mut dup = device.reserve_io(36)?;
    dup.fill(36, |i| values[[0, 5, 0, 2, 1, 5, 0, 4, 3][(i + i / 9) % 9]])?;
    for capacity in [3, 9] {
        let b = [xslot.bind_arg(&dup)];
        case!(
            format!("unique {capacity}"),
            row()?.unique(capacity, 9.5).map(|p| p.0),
            [b[0]],
            f32,
            f
        );
        case!(
            "unique count",
            row()?.unique(capacity, 9.5).map(|p| p.1),
            [b[0]],
            u32,
            |&v: &u32| v
        );
    }
    case!(
        "sort both ways",
        row()?.sort(true),
        [xslot.bind_arg(&x)],
        f32,
        f
    );
    for right in [false, true] {
        let b = [xslot.bind_arg(&x), v.bind_arg(&updates)];
        case!(
            format!("searchsorted {right}"),
            row()?.sort(false)?.searchsorted(&v, right),
            [b[0], b[1]],
            u32,
            |&v: &u32| v
        );
    }
    for (start, step) in [(0, 2), (8, -2), (3, 1)] {
        for op in [
            Scatter::Replace,
            Scatter::Add,
            Scatter::Product,
            Scatter::Minimum,
            Scatter::Maximum,
        ] {
            let b = [xslot.bind_arg(&x), v.bind_arg(&updates)];
            case!(
                format!("slice {op:?} {start} {step}"),
                row()?.slice_update(op, start, step, &v),
                [b[0], b[1]],
                f32,
                f
            );
        }
    }
    let b = [xslot.bind_arg(&x), m.bind_arg(&masks), v.bind_arg(&updates)];
    case!(
        "masked scatter",
        row()?.masked_scatter(&m, &v),
        [b[0], b[1], b[2]],
        f32,
        f
    );

    let rows = Dim::dynamic(1..=4)?;
    let scores = Input::new((rows, 9))?;
    let allowed = Input::<2, u8>::new((rows, 9))?;
    let mut runs = Vec::new();
    for stock in [true, false] {
        STOCK_INDEX.set(stock);
        super::scan::STOCK_SCAN.set(stock);
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&scores).argmax_where(1, &Tensor::input(&allowed))?);
        let plan = outputs.prepare(&mut ws);
        STOCK_INDEX.set(false);
        super::scan::STOCK_SCAN.set(false);
        let plan = plan?;
        let (mut sb, mut ab, mut yb) = (
            scores.reserve(device)?,
            allowed.reserve(device)?,
            y.reserve(device)?,
        );
        sb.fill([4, 9], |i| match (i * 7 + 1) % values.len() {
            0 if i / 9 == 3 => -f32::NAN,
            k => values[k],
        })?;
        ab.fill([4, 9], |i| u8::from(i % 4 == 1 || i % 7 == 0 || i >= 27))?;
        yb.poison(if stock { 0xa5 } else { 0x5a })?;
        plan.run(
            &mut ws,
            (scores.bind(&sb), allowed.bind(&ab)),
            [y.bind(&mut yb)],
        )?;
        runs.push(yb.read()?.to_vec());
    }
    assert_eq!(runs[0], runs[1], "argmax_where");
    Ok(())
}

#[cfg(tensil_cubecl)]
mod generated {
    use crate::rows::IndexSpec;
    use crate::{Error, Result};
    use cubecl_core::{self as cubecl, prelude::*, Compiler};
    use cubecl_cpp::{shared::CppCompiler, target::Cuda};
    use std::ffi::CString;

    // The baked spec: op, width, count, b, c, br, cr, size, start, step.
    const OP: usize = 0;
    const WIDTH: usize = 1;
    const COUNT: usize = 2;
    const BR: usize = 5;
    const CR: usize = 6;
    const START: usize = 8;
    const STEP: usize = 9;

    #[cube(no_debug_symbols)]
    fn row_id() -> u64 {
        u64::cast_from(CUBE_POS_X) * 128 + u64::cast_from(UNIT_POS_X)
    }

    // Ops 0 and 14, the stock gather of `count` columns per row; op 0 checks each index against the width.
    #[cube(no_debug_symbols)]
    #[allow(clippy::too_many_arguments)]
    fn gather<T: Numeric>(
        input: &[T],
        output: &mut [T],
        indices: &[u32],
        _updates: &[f32],
        status: &[Atomic<u32>],
        rows: u32,
        _width: u32,
        #[comptime] s: [u32; 10],
    ) {
        let (width, count, br) = comptime![(s[WIDTH], s[COUNT], s[BR])];
        let row = row_id();
        if row < u64::cast_from(rows) {
            let out = row * u64::cast_from(count);
            for i in 0..count {
                let j = indices[(row * u64::cast_from(br) + u64::cast_from(i)) as usize];
                if comptime![s[OP] == 14] || j < width {
                    output[(out + u64::cast_from(i)) as usize] =
                        input[(row * u64::cast_from(width) + u64::cast_from(j)) as usize];
                } else {
                    status[0].store(1u32);
                    output[(out + u64::cast_from(i)) as usize] = T::cast_from(0u32);
                }
            }
        }
    }

    // The stock `numeric_before`: NaNs last.
    #[cube(no_debug_symbols)]
    fn numeric_before(a: f32, b: f32) -> bool {
        !a.is_nan() && (b.is_nan() || a < b)
    }

    // Op 15, the stock masked argmax: the first NaN among allowed columns, else the first largest, else
    // u32::MAX. The width is the run's.
    #[cube(no_debug_symbols)]
    fn argmax_where(
        x: &[f32],
        output: &mut [u32],
        mask: &[u8],
        _updates: &[f32],
        _status: &[Atomic<u32>],
        rows: u32,
        width: u32,
    ) {
        let row = row_id();
        if row < u64::cast_from(rows) {
            let base = row * u64::cast_from(width);
            let mut best = u32::MAX.runtime();
            let mut done = false;
            let mut i = 0u32;
            while i < width && !done {
                let at = (base + u64::cast_from(i)) as usize;
                if mask[at] != 0 {
                    let v = x[at];
                    // While best is u32::MAX it reads this column, so x is never read past the row.
                    let peak =
                        x[(base + u64::cast_from(select(best == u32::MAX, i, best))) as usize];
                    if v.is_nan() {
                        best = i;
                        done = true;
                    } else if best == u32::MAX || v > peak {
                        best = i;
                    }
                }
                i += 1;
            }
            output[row as usize] = best;
        }
    }

    // Ops 6 and 7, the stock left and right binary search of each query in the row.
    #[cube(no_debug_symbols)]
    #[allow(clippy::too_many_arguments)]
    fn search(
        values: &[f32],
        result: &mut [u32],
        queries: &[f32],
        _updates: &[f32],
        _status: &[Atomic<u32>],
        rows: u32,
        _width: u32,
        #[comptime] s: [u32; 10],
    ) {
        let (width, count, br) = comptime![(s[WIDTH], s[COUNT], s[BR])];
        let row = row_id();
        if row < u64::cast_from(rows) {
            for i in 0..count {
                let query = queries[(row * u64::cast_from(br) + u64::cast_from(i)) as usize];
                let mut lo = 0u32;
                let mut hi = width.runtime();
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let value =
                        values[(row * u64::cast_from(width) + u64::cast_from(mid)) as usize];
                    let before = if comptime![s[OP] == 6] {
                        numeric_before(value, query)
                    } else {
                        !numeric_before(query, value)
                    };
                    if before {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                result[(row * u64::cast_from(count) + u64::cast_from(i)) as usize] = lo;
            }
        }
    }

    // Op 8, the stock masked scatter: the row, with its allowed columns replaced by updates in order.
    #[cube(no_debug_symbols)]
    #[allow(clippy::too_many_arguments)]
    fn masked(
        x: &[u32],
        y: &mut [u32],
        mask: &[u8],
        updates: &[f32],
        _status: &[Atomic<u32>],
        rows: u32,
        _width: u32,
        #[comptime] s: [u32; 10],
    ) {
        let (width, count, br, cr) = comptime![(s[WIDTH], s[COUNT], s[BR], s[CR])];
        let row = row_id();
        if row < u64::cast_from(rows) {
            let base = row * u64::cast_from(width);
            for c in 0..width {
                let at = (base + u64::cast_from(c)) as usize;
                y[at] = x[at];
            }
            let mut next = 0u32;
            let mut i = 0u32;
            while i < width && next < count {
                if mask[(row * u64::cast_from(br) + u64::cast_from(i)) as usize] != 0 {
                    y[(base + u64::cast_from(i)) as usize] = u32::reinterpret(
                        updates[(row * u64::cast_from(cr) + u64::cast_from(next)) as usize],
                    );
                    next += 1;
                }
                i += 1;
            }
        }
    }

    // Ops 1 to 5 and 9 to 13, the stock indexed and strided scatter: the row, then each update combined in
    // order. An indexed column past the width raises the status and is skipped.
    #[cube(no_debug_symbols)]
    #[allow(clippy::too_many_arguments)]
    fn scatter(
        x: &[u32],
        y: &mut [u32],
        indices: &[u32],
        updates: &[f32],
        status: &[Atomic<u32>],
        rows: u32,
        _width: u32,
        #[comptime] s: [u32; 10],
    ) {
        let (op, width, count, br, cr) = comptime![(s[OP], s[WIDTH], s[COUNT], s[BR], s[CR])];
        let kind = comptime![if op >= 9 { op - 8 } else { op }];
        let row = row_id();
        if row < u64::cast_from(rows) {
            let base = row * u64::cast_from(width);
            for c in 0..width {
                let at = (base + u64::cast_from(c)) as usize;
                y[at] = x[at];
            }
            for i in 0..count {
                let mut j = comptime![s[START]] + i * comptime![s[STEP]];
                if comptime![op <= 5] {
                    j = indices[(row * u64::cast_from(br) + u64::cast_from(i)) as usize];
                }
                if comptime![op <= 5] && j >= width {
                    status[0].store(1u32);
                } else {
                    let b = updates[(row * u64::cast_from(cr) + u64::cast_from(i)) as usize];
                    let at = (base + u64::cast_from(j)) as usize;
                    let a = f32::reinterpret(y[at]);
                    let value = if comptime![kind == 2] {
                        a + b
                    } else if comptime![kind == 3] {
                        a * b
                    } else if comptime![kind == 4] {
                        select(a.is_nan() || a < b, a, b)
                    } else if comptime![kind == 5] {
                        select(a.is_nan() || a > b, a, b)
                    } else {
                        b
                    };
                    y[at] = u32::reinterpret(value);
                }
            }
        }
    }

    pub(super) fn source(spec: IndexSpec) -> Result<CString> {
        let s = [
            spec.op, spec.width, spec.count, spec.b, spec.c, spec.br, spec.cr, spec.size,
            spec.start, spec.step,
        ];
        let b = KernelBuilder::new(
            KernelSettings::new(
                CubeDim::new_1d(128).into(),
                ExecutionMode::Unchecked,
                AddressType::U64,
            )
            .no_contraction()
            .no_debug_info()
            .kernel_name("row_index"),
        );
        let scope = &b.scope;
        macro_rules! buffer {
            ($ty:ty, $slot:literal) => {
                slice::from_raw_parts::<$ty>(
                    scope,
                    scope.global($slot, None, <$ty>::__expand_as_type(scope)),
                    0usize.into_expand(scope),
                    usize::MAX.into_expand(scope),
                )
            };
        }
        // The five pointers stock takes (input, output, arg, updates, status), then rows and the live width
        // in place of the spec, then the call.
        macro_rules! kernel {
            ($f:ident $(::<$t:ty>)?, $in:ty, $out:ty, $arg:ty $(, $spec:expr)?) => {{
                let (input, mut output, arg) = (buffer!($in, 0), buffer!($out, 1), buffer!($arg, 2));
                let (updates, status) = (buffer!(f32, 3), buffer!(Atomic<u32>, 4));
                use cubecl::ir::FuncOpExt;
                let scalar = || {
                    let ty = u32::__expand_as_type(scope);
                    let id = scope.state().entry_func.push_argument(scope.ctx(), ty);
                    scope.kernel_arg(id).into()
                };
                let (rows, width) = (scalar(), scalar());
                $f::expand$(::<$t>)?(
                    scope, &input, &mut output, &arg, &updates, &status, rows, width $(, $spec)?,
                )
            }};
        }
        match (spec.op, spec.size) {
            (0 | 14, 1) => kernel!(gather::<u8>, u8, u8, u32, s),
            (0 | 14, 2) => kernel!(gather::<u16>, u16, u16, u32, s),
            (0 | 14, _) => kernel!(gather::<u32>, u32, u32, u32, s),
            (15, _) => kernel!(argmax_where, f32, u32, u8),
            (6 | 7, _) => kernel!(search, f32, u32, f32, s),
            (8, _) => kernel!(masked, u32, u32, u8, s),
            _ => kernel!(scatter, u32, u32, u32, s),
        }
        let kernel = CppCompiler::<Cuda>::default()
            .compile(b.build(), &Default::default())
            .map_err(|_| Error::Device("could not lower CUDA row_index"))?;
        CString::new(kernel.source).map_err(|_| Error::Invalid("invalid CUDA row_index source"))
    }
}
