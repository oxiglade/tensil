use super::*;
use crate::pointwise::PointSpec;

const POINT_PTX: &CStr = ptx(concat!(include_str!("pointwise.ptx"), "\0"));

static POINT_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

#[cfg(all(test, tensil_cubecl))]
thread_local!(static STOCK_POINT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

// The generated kernel bakes its block size into its index.
#[cfg(tensil_cubecl)]
const _: () = assert!(crate::broadcast_binary::THREADS == 128);

pub(crate) struct PointPlan {
    kernel: Arc<BatchKernel>,
    spec: PointSpec,
    pub(super) generated_add: bool,
}

impl PointPlan {
    pub(crate) fn new(spec: PointSpec, fixed: bool) -> Result<Self> {
        #[cfg(all(test, tensil_cubecl))]
        let stock = STOCK_POINT.get();
        #[cfg(all(not(test), tensil_cubecl))]
        let stock = !select::EXPERIMENT;
        let (kernel, generated_add) = match fixed {
            #[cfg(tensil_cubecl)]
            true if select::EXPERIMENT
                || (matches!(
                    (spec.op, spec.width, spec.br, spec.bc),
                    (64, 256 | 1536, 0, 1) | (64, 1, 1, 0) | (66, 1536, 0, 1)
                ) && Entry::AddMul.enabled()) =>
            {
                use crate::broadcast_binary::{source, Target};
                (
                    nvrtc::load(&source(spec, Target::Cuda)?, c"broadcast_add")?,
                    true,
                )
            }
            #[cfg(tensil_cubecl)]
            false if generated::serves(spec.op) && !stock => (
                nvrtc::load(&generated::source(spec.op)?, c"pointwise")?,
                false,
            ),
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

#[cfg(tensil_cubecl)]
mod generated {
    use crate::{Error, Result};
    use cubecl_core::{self as cubecl, prelude::*, Compiler};
    use cubecl_cpp::{shared::CppCompiler, target::Cuda};
    use std::ffi::CString;

    pub(super) fn serves(op: u32) -> bool {
        matches!(op, 0..=45 | 64..=76 | 80..=91 | 96..=105 | 112..=116)
    }

    #[cube(no_debug_symbols)]
    fn sigmoid(x: f32) -> f32 {
        let e = f32::exp(-f32::abs(x));
        select(x < 0.0, e, 1.0f32) / (1.0f32 + e)
    }

    // The stock `extreme`: a NaN left operand wins, else the larger or smaller, the right on a tie.
    #[cube(no_debug_symbols)]
    fn extreme(a: f32, b: f32, #[comptime] max: bool) -> f32 {
        let wins = if comptime![max] { a > b } else { a < b };
        select(a.is_nan() || wins, a, b)
    }

    #[cube(no_debug_symbols)]
    fn hard_sigmoid(x: f32) -> f32 {
        extreme(extreme((x + 3.0f32) / 6.0f32, 0.0f32, true), 1.0f32, false)
    }

    #[cube(no_debug_symbols)]
    fn finite(x: f32) -> bool {
        !(x.is_nan() || x.is_inf())
    }

    // The float ops 0 to 76 on a and, for the binary ones, d.
    #[cube(no_debug_symbols)]
    #[allow(clippy::too_many_arguments)]
    fn float_op(
        a: f32,
        d: f32,
        c: f32,
        row: u32,
        col: u32,
        width: u32,
        queries: u32,
        p: f32,
        q: f32,
        r: f32,
        t: f32,
        #[comptime] op: u32,
    ) -> f32 {
        let zero = 0.0f32;
        let one = 1.0f32;
        let low = f32::reinterpret(0xff800000u32);
        let mut z = a;
        if comptime![op == 64] {
            z = a + d;
        }
        if comptime![op == 65] {
            z = a - d;
        }
        if comptime![op == 66] {
            z = a * d;
        }
        if comptime![op == 67] {
            z = a / d;
        }
        if comptime![op == 68] {
            z = f32::floor(a / d);
        }
        if comptime![op == 69] {
            let m = a % d;
            let signs = (u32::reinterpret(m) >> 31) != (u32::reinterpret(d) >> 31);
            z = select(m != zero && signs, m + d, m);
        }
        if comptime![op == 70] {
            z = f32::powf(a, d);
        }
        if comptime![op == 71] {
            z = extreme(a, d, true);
        }
        if comptime![op == 72] {
            z = extreme(a, d, false);
        }
        if comptime![op == 73] {
            z = f32::atan2(a, d);
        }
        if comptime![op == 74] {
            z = select(
                a == d,
                a + f32::reinterpret(0x3f317218u32),
                extreme(a, d, true) + f32::log1p(f32::exp(-f32::abs(a - d))),
            );
        }
        if comptime![op == 75] {
            z = extreme(extreme(a, d, true), c, false);
        }
        if comptime![op == 76] {
            let gate = extreme(a, p, false);
            let up = extreme(extreme(d, -p, true), p, false);
            z = (gate * sigmoid(q * gate)) * (up + r);
        }
        if comptime![op == 0] {
            z = f32::exp(a);
        }
        if comptime![op == 1] {
            z = f32::sin(a);
        }
        if comptime![op == 2] {
            z = f32::cos(a);
        }
        if comptime![op == 3] {
            z = a * sigmoid(a);
        }
        if comptime![op == 4] {
            z = a * (0.5f32 * Erfc::erfc(-a * 0.707_106_77f32));
        }
        if comptime![op == 5] {
            z = f32::abs(a);
        }
        if comptime![op == 6] {
            z = f32::ceil(a);
        }
        if comptime![op == 7] {
            z = f32::floor(a);
        }
        if comptime![op == 8] {
            z = f32::round(a);
        }
        if comptime![op == 9] {
            z = f32::trunc(a);
        }
        if comptime![op == 10] {
            z = select(a > zero, one, zero) - select(a < zero, one, zero);
        }
        if comptime![op == 11] {
            z = -a;
        }
        if comptime![op == 12] {
            z = one / a;
        }
        if comptime![op == 13] {
            z = f32::sqrt(a);
        }
        if comptime![op == 14] {
            z = one / f32::sqrt(a);
        }
        if comptime![op == 15] {
            z = a * a;
        }
        if comptime![op == 16] {
            z = f32::exp_m1(a);
        }
        if comptime![op == 17] {
            z = f32::ln(a);
        }
        if comptime![op == 18] {
            z = f32::log1p(a);
        }
        if comptime![op == 19] {
            z = f32::tan(a);
        }
        if comptime![op == 20] {
            z = f32::sinh(a);
        }
        if comptime![op == 21] {
            z = f32::cosh(a);
        }
        if comptime![op == 22] {
            z = f32::tanh(a);
        }
        if comptime![op == 23] {
            z = f32::asin(a);
        }
        if comptime![op == 24] {
            z = f32::acos(a);
        }
        if comptime![op == 25] {
            z = f32::atan(a);
        }
        if comptime![op == 26] {
            z = f32::asinh(a);
        }
        if comptime![op == 27] {
            z = f32::acosh(a);
        }
        if comptime![op == 28] {
            z = f32::atanh(a);
        }
        if comptime![op == 29] {
            z = Erf::erf(a);
        }
        if comptime![op == 30] {
            z = a.erf_inv();
        }
        if comptime![op == 31] {
            z = sigmoid(a);
        }
        if comptime![op == 32] {
            z = select(a.is_nan(), p, select(a.is_inf(), select(a < zero, r, q), a));
        }
        if comptime![op == 33] {
            z = select(a < zero, zero, a);
        }
        if comptime![op == 34] {
            z = a
                * (0.5f32
                    * (one
                        + f32::tanh(
                            f32::reinterpret(0x3f4c422au32) * (a + 0.044715f32 * a * a * a),
                        )));
        }
        if comptime![op == 35] {
            z = a * sigmoid(1.702f32 * a);
        }
        if comptime![op == 36] {
            z = select(a > zero, one, zero);
        }
        if comptime![op == 37] {
            z = select(a > zero, a, f32::exp_m1(a));
        }
        if comptime![op == 38] {
            z = hard_sigmoid(a);
        }
        if comptime![op == 39] {
            z = a * hard_sigmoid(a);
        }
        if comptime![op == 40] {
            z = extreme(a, zero, true) + f32::log1p(f32::exp(-f32::abs(a)));
        }
        if comptime![op == 41] {
            z = select(a < zero, p * a, a);
        }
        if comptime![op == 42] {
            z = select(
                a > zero,
                q * a * a + r * a,
                (f32::exp_m1(extreme(a, t, false)) - a) * p + r * a,
            );
        }
        if comptime![op == 43] {
            z = a * p;
        }
        if comptime![op == 44] {
            z = select(col <= width - queries + row % queries, a, low);
        }
        if comptime![op == 45] {
            let last = width - queries + row % queries;
            z = select(col <= last && last - col < u32::cast_from(p), a, low);
        }
        z
    }

    // The stock comparisons and classes 80 to 91, as a byte.
    #[cube(no_debug_symbols)]
    fn compare(a: f32, d: f32, p: f32, q: f32, r: f32, #[comptime] op: u32) -> bool {
        let mut z = false;
        if comptime![op == 80] {
            z = a == d;
        }
        if comptime![op == 81] {
            z = a != d;
        }
        if comptime![op == 82] {
            z = a < d;
        }
        if comptime![op == 83] {
            z = a <= d;
        }
        if comptime![op == 84] {
            z = a > d;
        }
        if comptime![op == 85] {
            z = a >= d;
        }
        if comptime![op == 86] {
            z = a == d
                || (finite(a) && finite(d) && f32::abs(a - d) <= q + p * f32::abs(d))
                || (r != 0.0f32 && a.is_nan() && d.is_nan());
        }
        if comptime![op == 87] {
            z = a.is_nan();
        }
        if comptime![op == 88] {
            z = a.is_inf();
        }
        if comptime![op == 89] {
            z = finite(a);
        }
        if comptime![op == 90] {
            z = a.is_inf() && a < 0.0f32;
        }
        if comptime![op == 91] {
            z = a.is_inf() && a > 0.0f32;
        }
        z
    }

    // The stock `pointwise` for one opcode, with the stock parameter list, so the launch is unchanged.
    #[cube(no_debug_symbols)]
    #[allow(clippy::too_many_arguments)]
    fn pointwise<X: Numeric, Y: Numeric, B: Numeric>(
        x: &[X],
        y: &mut [Y],
        b: &[B],
        c: &[B],
        count: u32,
        width: u32,
        queries: u32,
        br: u32,
        bc: u32,
        cr: u32,
        cc: u32,
        p: f32,
        q: f32,
        r: f32,
        t: f32,
        #[comptime] op: u32,
    ) {
        let i = CUBE_POS_X * 128 + UNIT_POS_X;
        if i < count {
            let (row, col) = (i / width, i % width);
            let bi = (u64::cast_from(row) * u64::cast_from(br)
                + u64::cast_from(col) * u64::cast_from(bc)) as usize;
            let ci = (u64::cast_from(row) * u64::cast_from(cr)
                + u64::cast_from(col) * u64::cast_from(cc)) as usize;
            let at = i as usize;
            if comptime![op >= 112] {
                if u32::cast_from(x[at]) != 0 {
                    y[at] = Y::cast_from(b[bi]);
                } else {
                    y[at] = Y::cast_from(c[ci]);
                }
            } else if comptime![op >= 100] {
                let a = u32::cast_from(x[at]);
                let mut d = 0u32;
                if comptime![op != 103] {
                    d = u32::cast_from(b[bi]);
                }
                let mut z = 0u32;
                if comptime![op == 100] {
                    z = a & d;
                } else if comptime![op == 101] {
                    z = a | d;
                } else if comptime![op == 102] {
                    z = a ^ d;
                } else if comptime![op == 103] {
                    z = !a;
                } else if d < 32 {
                    z = if comptime![op == 104] { a << d } else { a >> d };
                }
                y[at] = Y::cast_from(z);
            } else if comptime![op >= 96] {
                let a = u32::cast_from(x[at]) != 0;
                let mut d = false;
                if comptime![op != 99] {
                    d = u32::cast_from(b[bi]) != 0;
                }
                let z = if comptime![op == 96] {
                    a && d
                } else if comptime![op == 97] {
                    a || d
                } else if comptime![op == 98] {
                    a != d
                } else {
                    !a
                };
                y[at] = Y::cast_from(select(z, 1u32, 0u32));
            } else if comptime![op >= 80] {
                let a = f32::cast_from(x[at]);
                let mut d = 0.0f32;
                if comptime![op <= 86] {
                    d = f32::cast_from(b[bi]);
                }
                y[at] = Y::cast_from(select(compare(a, d, p, q, r, op), 1u32, 0u32));
            } else {
                let a = f32::cast_from(x[at]);
                let mut d = 0.0f32;
                let mut e = 0.0f32;
                if comptime![op >= 64] {
                    d = f32::cast_from(b[bi]);
                }
                if comptime![op == 75] {
                    e = f32::cast_from(c[ci]);
                }
                y[at] = Y::cast_from(float_op(a, d, e, row, col, width, queries, p, q, r, t, op));
            }
        }
    }

    pub(super) fn source(op: u32) -> Result<CString> {
        #[cfg(test)]
        LOWERED.set(LOWERED.get() + 1);
        let b = KernelBuilder::new(
            KernelSettings::new(
                CubeDim::new_1d(128).into(),
                ExecutionMode::Unchecked,
                AddressType::U64,
            )
            .no_contraction()
            .no_debug_info()
            .kernel_name("pointwise"),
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
        // x, y, b and c, then count, width, queries, op, br, bc, cr, cc and p, q, r, t: the stock order.
        macro_rules! kernel {
            ($x:ty, $y:ty, $b:ty) => {{
                let (x, mut y, bb, c) = (
                    buffer!($x, 0),
                    buffer!($y, 1),
                    buffer!($b, 2),
                    buffer!($b, 3),
                );
                use cubecl::ir::FuncOpExt;
                macro_rules! arg {
                    ($t:expr) => {{
                        let id = scope.state().entry_func.push_argument(scope.ctx(), $t);
                        scope.kernel_arg(id).into()
                    }};
                }
                let u = u32::__expand_as_type(scope);
                let f = f32::__expand_as_type(scope);
                let (count, width, queries) = (arg!(u), arg!(u), arg!(u));
                let _op: NativeExpand<u32> = arg!(u);
                let (br, bc, cr, cc) = (arg!(u), arg!(u), arg!(u), arg!(u));
                let (p, q, r, t) = (arg!(f), arg!(f), arg!(f), arg!(f));
                pointwise::expand::<$x, $y, $b>(
                    scope, &x, &mut y, &bb, &c, count, width, queries, br, bc, cr, cc, p, q, r, t,
                    op,
                )
            }};
        }
        match op {
            80..=91 => kernel!(f32, u8, f32),
            96..=99 => kernel!(u8, u8, u8),
            100..=105 => kernel!(u32, u32, u32),
            112..=114 => kernel!(u8, u32, u32),
            115 => kernel!(u8, u16, u16),
            116 => kernel!(u8, u8, u8),
            _ => kernel!(f32, f32, f32),
        }
        let kernel = CppCompiler::<Cuda>::default()
            .compile(b.build(), &Default::default())
            .map_err(|_| Error::Device("could not lower CUDA pointwise"))?;
        CString::new(kernel.source).map_err(|_| Error::Invalid("invalid CUDA pointwise source"))
    }

    // Every served opcode lowers, so CI sees a lowering failure before a device does.
    #[cfg(test)]
    #[test]
    fn every_served_pointwise_lowers() -> Result<()> {
        for op in (0..=255).filter(|&op| serves(op)) {
            source(op)?;
        }
        Ok(())
    }

    #[cfg(test)]
    thread_local!(pub(super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
}

// Every opcode of the generic kernel, generated against stock `pointwise` in the same process, bit for
// bit, including signed zeros, NaNs, subnormals and broadcast operands.
#[cfg(all(test, tensil_cubecl))]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_pointwise_matches_the_stock_kernel() -> Result<()> {
    use crate::{
        Binary, Bitwise, Classify, Comparison, Device, Dim, Input, Logical, Outputs, RowInput,
        RowProgram, Tensor, Unary,
    };
    let device = Device::Cuda;
    #[rustfmt::skip]
    let values = [
        f32::NAN, -f32::NAN, 0., -0., 1e-40, -1e-40, 1e-45, f32::INFINITY, f32::NEG_INFINITY, 1., -1.,
        0.5, -0.5, 2.25, -3.75, 0.999, -0.9999999, 1e-8, -80.5, 85., 100., 1e30, -7.25, 3., 0.1, -0.06,
    ];
    let slot = RowInput::matrix(1..=4, 16)?;
    let other = RowInput::matrix(1..=4, 16)?;
    let column = RowInput::matrix(1..=4, 1)?;
    let third = RowInput::matrix(1..=4, 16)?;
    let mut x = device.reserve_io(64)?;
    x.fill(64, |i| values[(i * 7 + i / 16) % values.len()])?;
    let mut y = device.reserve_io(64)?;
    y.fill(64, |i| match (i * 7 + i / 16) % values.len() {
        2 => -0.,
        3 => 0.,
        _ => values[(i * 11 + 5) % values.len()],
    })?;
    let mut z = device.reserve_io(64)?;
    z.fill(64, |i| values[(i * 5 + 3) % values.len()])?;
    let mut col = device.reserve_io(4)?;
    col.fill(4, |i| [2.5f32, -0., 0.75, -3.][i])?;
    let mut bytes = device.reserve_io(64)?;
    bytes.fill(64, |i| [0u8, 1, 2, 0, 255][(i * 3 + i / 16) % 5])?;
    let mut flags = device.reserve_io(64)?;
    flags.fill(64, |i| [1u8, 0, 0, 7][(i * 5 + 1) % 4])?;
    let mut words = device.reserve_io(64)?;
    words.fill(64, |i| (i as u32).wrapping_mul(0x9e37_79b1))?;
    let mut shifts = device.reserve_io(64)?;
    shifts.fill(64, |i| [0u32, 1, 5, 31, 32, 33, 200, 7][i % 8])?;
    let mut halves = device.reserve_io(64)?;
    halves.fill(64, |i| (i as u16).wrapping_mul(0x9e37))?;
    let mut halves2 = device.reserve_io(64)?;
    halves2.fill(64, |i| (i as u16).wrapping_mul(0x4f1b) ^ 0x8000)?;
    let mut lowered = false;
    macro_rules! case {
        ($what:expr, $prog:expr, [$($b:expr),*], $out:ty, $key:expr) => {{
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_POINT.set(stock);
                let before = generated::LOWERED.get();
                let mut ws = device.workspace()?;
                let plan = (|| -> Result<_> { $prog?.prepare(&mut ws, usize::MAX) })();
                STOCK_POINT.set(false);
                lowered = generated::LOWERED.get() > before;
                assert!(!(stock && lowered), "{}", $what);
                let plan = plan?;
                let mut out = device.reserve_io::<$out>(64)?;
                out.poison(if stock { 0xa5 } else { 0x5a })?;
                plan.run_bound_into(&mut ws, [$($b),*], &mut out)?;
                runs.push(out.read()?.iter().map($key).collect::<Vec<u32>>());
            }
            assert_eq!(runs[0], runs[1], "{}", $what);
        }};
    }
    let row = || RowProgram::new(&slot);
    let f = |v: &f32| v.to_bits();
    let byte = |&v: &u8| u32::from(v);
    let xb = slot.bind_arg(&x);
    for op in [
        Unary::Exp,
        Unary::Sin,
        Unary::Cos,
        Unary::Silu,
        Unary::Gelu,
        Unary::Abs,
        Unary::Ceil,
        Unary::Floor,
        Unary::Round,
        Unary::Trunc,
        Unary::Sign,
        Unary::Neg,
        Unary::Reciprocal,
        Unary::Sqrt,
        Unary::Rsqrt,
        Unary::Square,
        Unary::Expm1,
        Unary::Log,
        Unary::Log1p,
        Unary::Tan,
        Unary::Sinh,
        Unary::Cosh,
        Unary::Tanh,
        Unary::Asin,
        Unary::Acos,
        Unary::Atan,
        Unary::Asinh,
        Unary::Acosh,
        Unary::Atanh,
        Unary::Erf,
        Unary::ErfInv,
        Unary::Sigmoid,
        Unary::NanToNum,
        Unary::Relu,
        Unary::GeluTanh,
        Unary::GeluQuick,
        Unary::Step,
        Unary::Elu,
        Unary::HardSigmoid,
        Unary::HardSwish,
        Unary::Softplus,
    ] {
        case!(
            format!("{op:?}"),
            Ok::<_, crate::Error>(row()?.unary(op)),
            [xb],
            f32,
            f
        );
        assert!(lowered, "{op:?}");
    }
    case!(
        "nan_to_num",
        Ok::<_, crate::Error>(row()?.nan_to_num(1.5, 7., -7.)),
        [xb],
        f32,
        f
    );
    case!(
        "leaky_relu",
        Ok::<_, crate::Error>(row()?.leaky_relu(0.1)),
        [xb],
        f32,
        f
    );
    case!(
        "xielu",
        Ok::<_, crate::Error>(row()?.xielu(0.8, 0.8, 0.5, -1e-6)),
        [xb],
        f32,
        f
    );
    let pair = [xb, other.bind_arg(&y)];
    for op in [
        Binary::Add,
        Binary::Sub,
        Binary::Mul,
        Binary::Div,
        Binary::FloorDiv,
        Binary::Remainder,
        Binary::Pow,
        Binary::Maximum,
        Binary::Minimum,
        Binary::Atan2,
        Binary::LogAddExp,
    ] {
        case!(
            format!("{op:?}"),
            row()?.binary(op, &other),
            [pair[0], pair[1]],
            f32,
            f
        );
        let b = [xb, column.bind_arg(&col)];
        case!(
            format!("{op:?} by column"),
            row()?.binary(op, &column),
            [b[0], b[1]],
            f32,
            f
        );
    }
    let three = [xb, other.bind_arg(&y), third.bind_arg(&z)];
    case!(
        "clip",
        row()?.clip(&other, &third),
        [three[0], three[1], three[2]],
        f32,
        f
    );
    case!(
        "clamped_swiglu",
        row()?.clamped_swiglu(&other, 7., 1.702, 1.),
        [pair[0], pair[1]],
        f32,
        f
    );
    for op in [
        Comparison::Equal,
        Comparison::NotEqual,
        Comparison::Less,
        Comparison::LessEqual,
        Comparison::Greater,
        Comparison::GreaterEqual,
    ] {
        case!(
            format!("{op:?}"),
            row()?.compare(op, &other),
            [pair[0], pair[1]],
            u8,
            byte
        );
    }
    for nan in [false, true] {
        case!(
            format!("is_close {nan}"),
            row()?.is_close(&other, 1e-3, 1e-30, nan),
            [pair[0], pair[1]],
            u8,
            byte
        );
    }
    for op in [
        Classify::IsNan,
        Classify::IsInf,
        Classify::IsFinite,
        Classify::IsNegInf,
        Classify::IsPosInf,
    ] {
        case!(
            format!("{op:?}"),
            Ok::<_, crate::Error>(row()?.classify(op)),
            [xb],
            u8,
            byte
        );
    }
    let mask = || RowProgram::<u8>::typed(&slot);
    let logic = [slot.bind_arg(&bytes), other.bind_arg(&flags)];
    for op in [Logical::And, Logical::Or, Logical::Xor] {
        case!(
            format!("{op:?}"),
            mask()?.logical(op, &other),
            [logic[0], logic[1]],
            u8,
            byte
        );
    }
    case!(
        "not",
        Ok::<_, crate::Error>(mask()?.logical_not()),
        [logic[0]],
        u8,
        byte
    );
    let word = || RowProgram::<u32>::typed(&slot);
    let bits = [slot.bind_arg(&words), other.bind_arg(&shifts)];
    for op in [
        Bitwise::And,
        Bitwise::Or,
        Bitwise::Xor,
        Bitwise::LeftShift,
        Bitwise::RightShift,
    ] {
        case!(
            format!("{op:?}"),
            word()?.bitwise(op, &other),
            [bits[0], bits[1]],
            u32,
            |&v| v
        );
    }
    case!(
        "invert",
        Ok::<_, crate::Error>(word()?.bitwise_not()),
        [bits[0]],
        u32,
        |&v| v
    );
    let pick = [
        slot.bind_arg(&flags),
        other.bind_arg(&y),
        third.bind_arg(&z),
    ];
    case!(
        "select f32",
        mask()?.select::<f32>(&other, &third),
        [pick[0], pick[1], pick[2]],
        f32,
        f
    );
    let pick = [
        slot.bind_arg(&flags),
        other.bind_arg(&y),
        column.bind_arg(&col),
    ];
    case!(
        "select f32 by column",
        mask()?.select::<f32>(&other, &column),
        [pick[0], pick[1], pick[2]],
        f32,
        f
    );
    let pick = [
        slot.bind_arg(&flags),
        other.bind_arg(&halves),
        third.bind_arg(&halves2),
    ];
    case!(
        "select u16",
        mask()?.select::<u16>(&other, &third),
        [pick[0], pick[1], pick[2]],
        u16,
        |&v: &u16| v.into()
    );
    let pick = [
        slot.bind_arg(&flags),
        other.bind_arg(&bytes),
        third.bind_arg(&flags),
    ];
    case!(
        "select u8",
        mask()?.select::<u8>(&other, &third),
        [pick[0], pick[1], pick[2]],
        u8,
        byte
    );
    let (rows, width) = (Dim::dynamic(1..=4)?, Dim::dynamic(1..=16)?);
    let lhs = Input::new((rows, width))?;
    for rhs in [Input::new((rows, 1))?, Input::new((1, width))?] {
        for op in [
            Binary::Add,
            Binary::Sub,
            Binary::Mul,
            Binary::Div,
            Binary::Maximum,
            Binary::Minimum,
        ] {
            let value = Tensor::input(&lhs).binary(op, &Tensor::input(&rhs))?;
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_POINT.set(stock);
                let mut ws = device.workspace()?;
                let mut outputs = Outputs::new();
                let out = outputs.request(&value);
                let plan = outputs.prepare(&mut ws);
                STOCK_POINT.set(false);
                let plan = plan?;
                let (mut lb, mut rb) = (lhs.reserve(device)?, rhs.reserve(device)?);
                let mut ob = out.reserve(device)?;
                let mut got = Vec::new();
                for (n, w) in [(4, 16), (3, 9)] {
                    lb.fill([n, w], |i| values[(i * 7 + i / w) % values.len()])?;
                    let shape = if rhs.dims()[1] == 1.into() {
                        [n, 1]
                    } else {
                        [1, w]
                    };
                    rb.fill(shape, |i| {
                        [-0., 0., f32::NAN, 1e-40, 2.25, -3.75, 0.5, 1e30][i % 8]
                    })?;
                    ob.poison(if stock { 0xa5 } else { 0x5a })?;
                    plan.run(&mut ws, [lhs.bind(&lb), rhs.bind(&rb)], [out.bind(&mut ob)])?;
                    got.push(ob.read()?.iter().map(f).collect::<Vec<_>>());
                }
                runs.push(got);
            }
            assert_eq!(runs[0], runs[1], "{op:?} broadcast across a dynamic width");
        }
    }
    let scores = Input::new((Dim::dynamic(1..=4)?, 16))?;
    let t = Tensor::input(&scores);
    for (what, value) in [
        ("scale", &t * 0.37),
        ("mask_causal", t.mask_causal()?),
        ("mask_window", t.mask_window(3)?),
    ] {
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_POINT.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let out = outputs.request(&value);
            let plan = outputs.prepare(&mut ws);
            STOCK_POINT.set(false);
            let plan = plan?;
            let (mut sb, mut ob) = (scores.reserve(device)?, out.reserve(device)?);
            let mut got = Vec::new();
            for n in [4, 1, 3] {
                sb.fill([n, 16], |i| values[(i * 7 + n) % values.len()])?;
                ob.poison(if stock { 0xa5 } else { 0x5a })?;
                plan.run(&mut ws, [scores.bind(&sb)], [out.bind(&mut ob)])?;
                got.push(ob.read()?.iter().map(f).collect::<Vec<_>>());
            }
            runs.push(got);
        }
        assert_eq!(runs[0], runs[1], "{what}");
    }
    Ok(())
}
