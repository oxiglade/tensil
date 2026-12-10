use super::mx::{e2m1, unpack, Quad};
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// Output (row, col) of the stock 32-wide threadgroups over (width, rows): with d[3] the residual's ReLU.
#[cube(no_debug_symbols)]
fn store(y: &mut [f32], r: &[f32], d: &[u32], col: u32, row: u32, sum: f32) {
    let i = row * d[2] + col;
    let out = if d[3] != 0 {
        f32::max(0.0f32, sum + r[i as usize])
    } else {
        sum
    };
    y[i as usize] = out;
}

// project_f32: FP32 or, with `bf16`, BF16 weights, one row per output.
#[cube(no_debug_symbols)]
fn dense<W: CubePrimitive>(
    x: &[f32],
    r: &[f32],
    w: &[W],
    y: &mut [f32],
    d: &[u32],
    #[comptime] bf16: bool,
) {
    let (col, row) = (ABSOLUTE_POS_X, CUBE_POS_Y);
    if col < d[2] && row < d[0] {
        let k = d[1];
        let mut sum = 0.0f32;
        for i in 0..k {
            let v = w[(col * k + i) as usize];
            let v = if comptime![bf16] {
                f32::reinterpret(u32::cast_from(v) << 16)
            } else {
                f32::cast_from(v)
            };
            sum += v * x[(row * k + i) as usize];
        }
        store(y, r, d, col, row, sum);
    }
}

// project_fp4: MXFP4 blocks of 32 with power-of-two scales or, with `nv`, NVFP4 blocks of 16 with scales
// looked up in `table`; e2m1 from a threadgroup table, as the stock reads its constant one.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn fp4(
    x: &[f32],
    r: &[f32],
    w: &[u8],
    y: &mut [f32],
    d: &[u32],
    scales: &[u8],
    table: &[f32],
    #[comptime] nv: bool,
) {
    let table16 = e2m1(UNIT_POS);
    let (col, row) = (ABSOLUTE_POS_X, CUBE_POS_Y);
    if col < d[2] && row < d[0] {
        let groups = d[1];
        let bytes = if comptime![nv] { 8u32 } else { 16u32 };
        let mut sum = 0.0f32;
        for g in 0..groups {
            let block = col * groups + g;
            let scale = if comptime![nv] {
                table[scales[block as usize] as usize]
            } else {
                f32::reinterpret(u32::cast_from(scales[block as usize]) << 23)
            };
            let k = (row * groups + g) * (2 * bytes);
            for j in 0..bytes {
                let pair = u32::cast_from(w[(block * bytes + j) as usize]);
                sum += (table16[(pair & 15) as usize] * scale) * x[(k + 2 * j) as usize];
                sum += (table16[(pair >> 4) as usize] * scale) * x[(k + 2 * j + 1) as usize];
            }
        }
        store(y, r, d, col, row, sum);
    }
}

// The signed `bits`-bit code at `code`'s low bits, as FP32.
#[cube(no_debug_symbols)]
fn signed(code: u32, #[comptime] bits: u32) -> f32 {
    let sign = 1u32 << (bits - 1);
    f32::cast_from(i32::cast_from(code ^ sign) - i32::cast_from(sign))
}

// project_int: `bits`-bit codes with one FP32 scale per output, rows packed `stride` bytes apart; 4-bit
// codes interleave 32 outputs a byte at a time.
#[cube(no_debug_symbols)]
fn int(
    x: &[f32],
    r: &[f32],
    w: &[u8],
    y: &mut [f32],
    d: &[u32],
    scales: &[f32],
    #[comptime] bits: u32,
) {
    let (col, row) = (ABSOLUTE_POS_X, CUBE_POS_Y);
    if col < d[2] && row < d[0] {
        let n = d[1];
        let sign = 1u32 << (bits - 1);
        let stride = (n / 8) * bits + ((n % 8) * bits).div_ceil(8);
        let xs = row * n;
        let scale = scales[col as usize];
        let mut sum = 0.0f32;
        let mut k = 0u32;
        let mut at = col * stride;
        if comptime![bits == 4] {
            let first = col & !31u32;
            let lanes = u32::min(32u32, d[2] - first);
            at = first * stride + (col - first);
            while k + 1 < n {
                let pair = u32::cast_from(w[(at + (k / 2) * lanes) as usize]);
                sum += (signed(pair & 15, 4u32) * scale) * x[(xs + k) as usize];
                sum += (signed(pair >> 4, 4u32) * scale) * x[(xs + k + 1) as usize];
                k += 2;
            }
            if k < n {
                at += (k / 2) * lanes;
            }
        }
        let mut shift = 0u32;
        while k < n {
            let mut pair = u32::cast_from(w[at as usize]);
            if shift + bits > 8 {
                pair |= u32::cast_from(w[(at + 1) as usize]) << 8;
            }
            let code = (pair >> shift) & (2 * sign - 1);
            sum += (signed(code, bits) * scale) * x[(xs + k) as usize];
            shift += bits;
            at += shift / 8;
            shift %= 8;
            k += 1;
        }
        store(y, r, d, col, row, sum);
    }
}

// The power-of-two scale of MXFP4 code `pos`'s block of eight.
#[cube(no_debug_symbols)]
fn mx_scale(scales: &[u8], pos: u32) -> f32 {
    f32::reinterpret(u32::cast_from(scales[(pos / 8) as usize]) << 23)
}

// project_mx_vec: one simdgroup per output, or per four outputs with `four`, and row, over MXFP4 codes.
#[cube(no_debug_symbols)]
fn mx_vec(
    x: &[Quad],
    codes: &[u16],
    y: &mut [f32],
    d: &[u32],
    scales: &[u8],
    #[comptime] four: bool,
) {
    let lane = UNIT_POS % 32;
    let mut table = e2m1(lane);
    let (k4, row) = (d[1] * 8, CUBE_POS_Y);
    if comptime![four] {
        let col = CUBE_POS_X * 4;
        let mut sums = Array::<f32>::new(4usize);
        #[unroll]
        for j in 0..4usize {
            sums[j] = 0.0f32;
        }
        let mut k = 2 * lane;
        while k < k4 {
            let (a, b) = (x[(row * k4 + k) as usize], x[(row * k4 + k + 1) as usize]);
            #[unroll]
            for j in 0..4u32 {
                let pos = (col + j) * k4 + k;
                let s = mx_scale(scales, pos);
                sums[j as usize] += unpack(codes[pos as usize], s, &mut table).dot(a)
                    + unpack(codes[(pos + 1) as usize], s, &mut table).dot(b);
            }
            k += 64;
        }
        #[unroll]
        for j in 0..4u32 {
            let sum = plane_sum(sums[j as usize]);
            if lane == 0 {
                y[(row * d[2] + col + j) as usize] = sum;
            }
        }
    } else {
        let col = CUBE_POS_X;
        let mut sum = 0.0f32;
        let mut k = lane;
        while k < k4 {
            let pos = col * k4 + k;
            sum += unpack(codes[pos as usize], mx_scale(scales, pos), &mut table)
                .dot(x[(row * k4 + k) as usize]);
            k += 32;
        }
        sum = plane_sum(sum);
        if lane == 0 {
            y[(row * d[2] + col) as usize] = sum;
        }
    }
}

// The stock fallback projection a plan reports as `variant`: 1 project_f32, 2 project_f32 over BF16
// weights, 3 project_fp4 over MXFP4, 4 over NVFP4, 8 + bits project_int, 17 and 20 project_mx_vec over one
// and four outputs. NVFP4 and int keep the stock's `fp contract(off)`; the
// others' contraction stays as Metal compiles the stock text.
pub(super) fn source(variant: u32) -> Result<CString> {
    let (name, contract) = match variant {
        1 | 2 => ("project_f32", true),
        3 => ("project_fp4", true),
        4 => ("project_fp4", false),
        10..=16 => ("project_int", false),
        17 | 20 => ("project_mx_vec", true),
        _ => return Err(Error::Unsupported("Metal projection variant")),
    };
    let settings = KernelSettings::new(
        CubeDim::new_1d(32).into(),
        ExecutionMode::Unchecked,
        AddressType::U32,
    )
    .no_debug_info()
    .kernel_name(name);
    let builder = KernelBuilder::new(if contract {
        settings
    } else {
        settings.no_contraction()
    });
    let scope = &builder.scope;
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
    let global = |slot| scope.global(slot, None, <f32>::__expand_as_type(scope));
    let view = |global| {
        slice::from_raw_parts::<f32>(
            scope,
            global,
            0usize.into_expand(scope),
            usize::MAX.into_expand(scope),
        )
    };
    let mut y = buffer!(f32, 3);
    let d = buffer!(u32, 4);
    if variant > 16 {
        let x = buffer!(Quad, 0);
        let (codes, scales) = (buffer!(u16, 2), buffer!(u8, 5));
        mx_vec::expand(scope, &x, &codes, &mut y, &d, &scales, variant == 20)
    } else {
        let gx = global(0);
        let (x, r) = (view(gx), buffer!(f32, 1));
        match variant {
            1 => dense::expand::<f32>(scope, &x, &r, &buffer!(f32, 2), &mut y, &d, false),
            2 => dense::expand::<u16>(scope, &x, &r, &buffer!(u16, 2), &mut y, &d, true),
            3 | 4 => {
                let (w, scales) = (buffer!(u8, 2), buffer!(u8, 5));
                let table = view(if variant == 4 { global(6) } else { gx });
                fp4::expand(scope, &x, &r, &w, &mut y, &d, &scales, &table, variant == 4)
            }
            _ => {
                let (w, scales) = (buffer!(u8, 2), buffer!(f32, 5));
                int::expand(scope, &x, &r, &w, &mut y, &d, &scales, variant - 8)
            }
        }
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal projection"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal projection source"))
}
