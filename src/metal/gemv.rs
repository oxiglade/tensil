use super::mx::Quad;
use super::tile::{widen, Bf16x4};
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
    x4: &[Quad],
    w4: &[Bf16x4],
    y: &mut [f32],
    dims: &[u32],
    rot: &[u32],
    shape: &[u32],
    #[comptime] kind: u32,
    #[comptime] quartet: bool,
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
    // One pass over x for all four rows, four inputs and four of each row's weights per load, as the stock
    // decode_gemv and decode_gemv_residual are written; quartets take two quads per lane per step.
    if comptime![quartet || kind < 2] {
        let quads = comptime![if quartet { 2u32 } else { 1u32 }];
        #[unroll]
        for r in 0..4usize {
            sums[r] = 0.0;
        }
        let stride = k / 4;
        let mut block = lane * quads;
        while block < stride {
            #[unroll]
            for q in 0..quads {
                let input = x4[(block + q) as usize];
                #[unroll]
                for r in 0..4usize {
                    let weights = widen(w4[(rows[r] * stride + block + q) as usize]);
                    #[unroll]
                    for e in 0..4usize {
                        sums[r] += input.extract(e) * weights.extract(e);
                    }
                }
            }
            block += 32 * quads;
        }
        #[unroll]
        for r in 0..4usize {
            sums[r] = plane_sum(sums[r]);
        }
    } else {
        #[unroll]
        for r in 0..4usize {
            sums[r] = plane_sum(row_dot(x, w, rows[r], k, lane, 8u32));
        }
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
pub(super) fn source(kind: u32, quartet: bool) -> Result<CString> {
    let (name, threads) = match kind {
        0 => ("decode_gemv", 256),
        1 => ("decode_gemv_residual", 256),
        2 if quartet => ("decode_gemv_quartet", 256),
        3 if quartet => ("decode_gemv_quartet_qkv", 128),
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
    macro_rules! view {
        ($ty:ty, $global:expr) => {
            slice::from_raw_parts::<$ty>(
                scope,
                $global,
                0usize.into_expand(scope),
                usize::MAX.into_expand(scope),
            )
        };
    }
    macro_rules! global {
        ($ty:ty, $slot:literal) => {
            scope.global($slot, None, <$ty>::__expand_as_type(scope))
        };
    }
    let (x, w, x4, w4) = if quartet || kind < 2 {
        let (gx, gw) = (global!(Quad, 0), global!(Bf16x4, 2));
        let (x, w) = (view!(f32, gx), view!(u32, gw));
        (x, w, view!(Quad, gx), view!(Bf16x4, gw))
    } else {
        let (x, w) = (view!(f32, global!(f32, 0)), view!(u32, global!(u32, 2)));
        let (x4, w4) = (x.expand.clone().into(), w.expand.clone().into());
        (x, w, x4, w4)
    };
    let mut y = view!(f32, global!(f32, 3));
    let gd = global!(u32, 4);
    let dims = view!(u32, gd);
    let residual = view!(f32, global!(f32, 1));
    let (gr, gs) = if kind == 3 {
        (global!(u32, 5), global!(u32, 6))
    } else {
        (gd, gd)
    };
    let (rot, shape) = (view!(u32, gr), view!(u32, gs));
    gemv::expand(
        scope, &x, &residual, &w, &x4, &w4, &mut y, &dims, &rot, &shape, kind, quartet,
    );
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal decode GEMV"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal decode GEMV source"))
}
