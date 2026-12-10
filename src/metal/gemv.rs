use super::mx::Quad;
use super::tile::{put4, tile_mma, widen, Bf16x4};
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// BF16 element `e` of the packed weights, widened to FP32; `odd` is e's parity, known when e is.
#[cube(no_debug_symbols)]
fn weight(w: &[u32], e: u32, #[comptime] odd: bool) -> f32 {
    let word = w[(e / 2) as usize];
    if comptime![odd] {
        f32::reinterpret(word & 0xffff0000u32)
    } else {
        f32::reinterpret(word << 16)
    }
}

// The lane's share of row `row`'s dot with x over `k` inputs, `per` inputs per block and blocks lane,
// lane + 32, ..., each product added in input order, as the stock GEMVs do.
#[cube(no_debug_symbols)]
fn row_dot(x: &[f32], w: &[u32], row: u32, k: u32, lane: u32, #[comptime] per: u32) -> f32 {
    let mut total = 0.0f32;
    let mut block = lane;
    while block < k / per {
        let at = row * k + per * block;
        #[unroll]
        for e in 0..per {
            total += x[(per * block + e) as usize] * weight(w, at + e, e % 2 == 1);
        }
        block += 32;
    }
    total
}

// The stock decode GEMVs for one token, each simdgroup four rows of BF16 weights against FP32 x of
// dims[1] inputs. Kind 0 is `decode_gemv`, 1 `decode_gemv_residual` (residual plus the sum), 2
// `decode_gemv_wide4` (eight inputs per block, residual when dims[3] says so) and 3 `decode_gemv_qkv`,
// wide4 ending in post_qkv's bias and, when shape[0] holds the width, RoPE on columns c, c+1, c+64, c+65.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemv(
    x: &[f32],
    residual: &[f32],
    w: &[u32],
    y: &mut [f32],
    dims: &[u32],
    rot: &[u32],
    shape: &[u32],
    #[comptime] kind: u32,
) {
    let group = ABSOLUTE_POS_X / 32;
    let lane = UNIT_POS % 32;
    let k = dims[1];
    let mut rows = Array::<u32>::new(4usize);
    #[unroll]
    for r in 0..4u32 {
        rows[r as usize] = group * 4 + r;
    }
    if comptime![kind == 3] {
        if shape[0] != 0 {
            let first = group / 32 * 128 + group % 32 * 2;
            rows[0] = first;
            rows[1] = first + 1;
            rows[2] = first + 64;
            rows[3] = first + 65;
        }
    }
    let mut sums = Array::<f32>::new(4usize);
    #[unroll]
    for r in 0..4usize {
        let dot = if comptime![kind < 2] {
            row_dot(x, w, rows[r], k, lane, 4u32)
        } else {
            row_dot(x, w, rows[r], k, lane, 8u32)
        };
        sums[r] = plane_sum(dot);
    }
    if lane == 0 {
        if comptime![kind == 3] {
            if shape[0] == 0 {
                #[unroll]
                for r in 0..4usize {
                    y[(shape[1] + rows[r]) as usize] = sums[r] + residual[(rows[r] % 256) as usize];
                }
            } else {
                #[unroll]
                for r in 0..2usize {
                    let col = rows[r];
                    let a = sums[r] + residual[col as usize];
                    let b = sums[r + 2] + residual[(col + 64) as usize];
                    let m = col % 64 * 4;
                    let r0 = f32::reinterpret(rot[m as usize]);
                    let r1 = f32::reinterpret(rot[(m + 1) as usize]);
                    let r2 = f32::reinterpret(rot[(m + 2) as usize]);
                    let r3 = f32::reinterpret(rot[(m + 3) as usize]);
                    y[(shape[1] + col) as usize] = (0.0f32 + r0 * a) + (0.0f32 + r1 * b);
                    y[(shape[1] + col + 64) as usize] = (0.0f32 + r2 * a) + (0.0f32 + r3 * b);
                }
            }
        } else {
            #[unroll]
            for r in 0..4usize {
                let row = rows[r];
                let mut out = sums[r];
                if comptime![kind == 1] {
                    out = residual[row as usize] + sums[r];
                }
                if comptime![kind == 2] {
                    if dims[3] != 0 {
                        out = residual[row as usize] + sums[r];
                    }
                }
                y[row as usize] = out;
            }
        }
    }
}

// Kind 0 `decode_gemv`, 1 `decode_gemv_residual`, 2 `decode_gemv_wide4`, 3 `decode_gemv_qkv`. Their float
// contraction stays as Metal compiles the stock text.
pub(super) fn source(kind: u32) -> Result<CString> {
    let (name, threads) = match kind {
        0 => ("decode_gemv", 256),
        1 => ("decode_gemv_residual", 256),
        2 => ("decode_gemv_wide4", 256),
        3 => ("decode_gemv_qkv", 128),
        _ => return Err(Error::Unsupported("Metal decode GEMV kind")),
    };
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(threads).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_debug_info()
        .kernel_name(name),
    );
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
    let (x, w) = (buffer!(f32, 0), buffer!(u32, 2));
    let mut y = buffer!(f32, 3);
    let global = |slot| scope.global(slot, None, <u32>::__expand_as_type(scope));
    let view = |global| {
        slice::from_raw_parts::<u32>(
            scope,
            global,
            0usize.into_expand(scope),
            usize::MAX.into_expand(scope),
        )
    };
    let gd = global(4);
    let dims = view(gd);
    let residual = buffer!(f32, 1);
    let (gr, gs) = if kind == 3 {
        (global(5), global(6))
    } else {
        (gd, gd)
    };
    let (rot, shape) = (view(gr), view(gs));
    gemv::expand(scope, &x, &residual, &w, &mut y, &dims, &rot, &shape, kind);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal decode GEMV"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal decode GEMV source"))
}

// The stock `decode_mma`: one token against BF16 weights of dims[1] inputs, each of four simdgroups eight
// outputs as an 8x8 FP32 MMA whose A holds x in row 0 and zeros below, staging 64 inputs per step.
#[cube(no_debug_symbols)]
fn mma(x: &[Quad], w: &[Bf16x4], y: &mut [f32], d: &[u32]) {
    let tid = UNIT_POS;
    let (sg, lane) = (tid / 32, tid % 32);
    let qid = lane / 4;
    let sm = (qid & 4) + (lane / 2) % 4;
    let sn = (qid & 2) * 2 + (lane % 2) * 2;
    let mut xs = Shared::<[f32]>::new_slice(64usize);
    let mut ws = Shared::<[f32]>::new_slice(2048usize);
    let col = CUBE_POS_X * 32 + sg * 8;
    let k4 = d[1] / 4;
    let mut acc = Array::<f32>::new(2usize);
    acc[0] = 0.0f32;
    acc[1] = 0.0f32;
    let mut k = 0u32;
    while k < k4 {
        if tid < 16 {
            put4(&mut xs, 4 * tid, x[(k + tid) as usize]);
        }
        #[unroll]
        for h in 0..4u32 {
            let t = lane + 32 * h;
            let v = widen(w[((col + t / 16) * k4 + k + t % 16) as usize]);
            put4(&mut ws, sg * 512 + 4 * t, v);
        }
        sync_cube();
        #[unroll]
        for j in 0..8u32 {
            let mut a = Array::<f32>::new(2usize);
            let mut b = Array::<f32>::new(2usize);
            a[0] = 0.0f32;
            a[1] = 0.0f32;
            if sm == 0 {
                a[0] = xs[(8 * j + sn) as usize];
                a[1] = xs[(8 * j + sn + 1) as usize];
            }
            let at = sg * 512 + sn * 64 + 8 * j + sm;
            b[0] = ws[at as usize];
            b[1] = ws[(at + 64) as usize];
            tile_mma(&mut acc, &a, &b, 1u32, 1u32);
        }
        sync_cube();
        k += 16;
    }
    if sm == 0 {
        y[(col + sn) as usize] = acc[0];
        y[(col + sn + 1) as usize] = acc[1];
    }
}

pub(super) fn mma_source() -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_debug_info()
        .kernel_name("decode_mma"),
    );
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
    let (x, w, dims) = (buffer!(Quad, 0), buffer!(Bf16x4, 2), buffer!(u32, 4));
    let mut y = buffer!(f32, 3);
    mma::expand(scope, &x, &w, &mut y, &dims);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal decode_mma"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal decode_mma source"))
}
