use super::mx::Quad;
use super::tile::{put4, tile_mma, widen, Bf16x4};
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// One `rows`-row group of the stock `mlp_k64`: 2x2 simdgroups over `rows` by 32 outputs, A read from x
// directly and 64-wide K slabs of BF16 weights staged at a pitch of 68 floats.
#[cube(no_debug_symbols)]
fn k64(
    x: &[f32],
    w: &[Bf16x4],
    y: &mut [f32],
    d: &[u32],
    ws: &mut Shared<[f32]>,
    #[comptime] rows: u32,
) {
    let (kk, n) = (d[1], d[2]);
    let tid = UNIT_POS;
    let (sg, lane) = (tid / 32, tid % 32);
    let qid = lane / 4;
    let sm = (qid & 4) + (lane / 2) % 4;
    let sn = (qid & 2) * 2 + (lane % 2) * 2;
    let row = CUBE_POS_Y * rows + (sg / 2) * comptime![rows / 2];
    let col = CUBE_POS_X * 32;
    let c = (sg % 2) * 16;
    let ni = comptime![rows / 16];
    let mut acc = Array::<f32>::new(comptime![(4 * ni) as usize]);
    #[unroll]
    for e in 0..comptime![4 * ni] {
        acc[e as usize] = f32::reinterpret(0u32);
    }
    let mut k = 0u32;
    while k < kk {
        #[unroll]
        for h in 0..4u32 {
            let t = tid + 128 * h;
            let v = widen(w[((col + t / 16) * (kk / 4) + k / 4 + t % 16) as usize]);
            put4(ws, (t / 16) * 68 + 4 * (t % 16), v);
        }
        sync_cube();
        #[unroll]
        for z in 0..8u32 {
            let mut a = Array::<f32>::new(comptime![(2 * ni) as usize]);
            let mut b = Array::<f32>::new(4usize);
            #[unroll]
            for i in 0..ni {
                let at = (row + 8 * i + sm) * kk + k + 8 * z + sn;
                a[(2 * i) as usize] = x[at as usize];
                a[(2 * i + 1) as usize] = x[(at + 1) as usize];
            }
            #[unroll]
            for j in 0..2u32 {
                let at = (c + 8 * j + sn) * 68 + 8 * z + sm;
                b[(2 * j) as usize] = ws[at as usize];
                b[(2 * j + 1) as usize] = ws[(at + 68) as usize];
            }
            tile_mma(&mut acc, &a, &b, ni, 2u32);
        }
        sync_cube();
        k += 64;
    }
    #[unroll]
    for i in 0..ni {
        #[unroll]
        for j in 0..2u32 {
            let at = (row + 8 * i + sm) * n + col + c + 8 * j + sn;
            let cell = ((i * 2 + j) * 2) as usize;
            y[at as usize] = acc[cell];
            y[(at + 1) as usize] = acc[cell + 1];
        }
    }
}

// The stock `mlp_k64` for 1536 <-> 8960 BF16 projections: one 32-row group at 32 rows, 64-row groups
// otherwise. d holds M, K and N.
#[cube(no_debug_symbols)]
fn mlp_k64(x: &[f32], w: &[Bf16x4], y: &mut [f32], d: &[u32]) {
    let mut ws = Shared::<[f32]>::new_slice(comptime![(32 * 68) as usize]);
    if d[0] == 32 {
        k64(x, w, y, d, &mut ws, 32u32);
    } else {
        k64(x, w, y, d, &mut ws, 64u32);
    }
}

// The stock `expand16`: 2x2 simdgroups over a 64x64 tile, each owning interleaved 8x8 cells 16 apart,
// with 16-wide K slabs of x and BF16 weights staged at a pitch of 20 floats.
#[cube(no_debug_symbols)]
fn expand16(x: &[Quad], w: &[Bf16x4], y: &mut [f32], d: &[u32]) {
    let (k4, n) = (d[1] / 4, d[2]);
    let tid = UNIT_POS;
    let (sg, lane) = (tid / 32, tid % 32);
    let qid = lane / 4;
    let sm = (qid & 4) + (lane / 2) % 4;
    let sn = (qid & 2) * 2 + (lane % 2) * 2;
    let row = CUBE_POS_Y * 64;
    let col = CUBE_POS_X * 64;
    let (tm, tn) = ((sg / 2) * 8, (sg % 2) * 8);
    let mut xs = Shared::<[f32]>::new_slice(comptime![(64 * 20) as usize]);
    let mut ws = Shared::<[f32]>::new_slice(comptime![(64 * 20) as usize]);
    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for e in 0..32usize {
        acc[e] = f32::reinterpret(0u32);
    }
    let mut k = 0u32;
    while k < k4 {
        #[unroll]
        for h in 0..2u32 {
            let t = tid + 128 * h;
            let at = (t / 4) * 20 + 4 * (t % 4);
            put4(&mut xs, at, x[((row + t / 4) * k4 + k + t % 4) as usize]);
            put4(
                &mut ws,
                at,
                widen(w[((col + t / 4) * k4 + k + t % 4) as usize]),
            );
        }
        sync_cube();
        #[unroll]
        for z in 0..2u32 {
            let mut a = Array::<f32>::new(8usize);
            let mut b = Array::<f32>::new(8usize);
            #[unroll]
            for i in 0..4u32 {
                let at = (tm + 16 * i + sm) * 20 + 8 * z + sn;
                a[(2 * i) as usize] = xs[at as usize];
                a[(2 * i + 1) as usize] = xs[(at + 1) as usize];
                let at = (tn + 16 * i + sn) * 20 + 8 * z + sm;
                b[(2 * i) as usize] = ws[at as usize];
                b[(2 * i + 1) as usize] = ws[(at + 20) as usize];
            }
            tile_mma(&mut acc, &a, &b, 4u32, 4u32);
        }
        sync_cube();
        k += 4;
    }
    #[unroll]
    for i in 0..4u32 {
        #[unroll]
        for j in 0..4u32 {
            let at = (row + tm + 16 * i + sm) * n + col + tn + 16 * j + sn;
            let cell = ((i * 4 + j) * 2) as usize;
            y[at as usize] = acc[cell];
            y[(at + 1) as usize] = acc[cell + 1];
        }
    }
}

pub(super) fn source(wide: bool) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(if wide { "expand16" } else { "mlp_k64" }),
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
    let (w, d) = (buffer!(Bf16x4, 2), buffer!(u32, 4));
    let mut y = buffer!(f32, 3);
    if wide {
        expand16::expand(scope, &buffer!(Quad, 0), &w, &mut y, &d);
    } else {
        mlp_k64::expand(scope, &buffer!(f32, 0), &w, &mut y, &d);
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal MLP tile"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal MLP tile source"))
}

// The stock expert `activate`: each pair of the up projection plus its bias, the first clamped above at
// 7 through a sigmoid-weighted linear unit, times the second clamped to ±7 plus one.
#[cube(no_debug_symbols)]
fn activate(z: &[f32], bias: &[f32], h: &mut [f32], width: &[u32]) {
    let x = CUBE_POS_X * 32 + UNIT_POS;
    let w = width[0];
    if x < w {
        let i = CUBE_POS_Y * w + x;
        let a = z[(2 * i) as usize] + bias[(2 * x) as usize];
        let b = z[(2 * i + 1) as usize] + bias[(2 * x + 1) as usize];
        let g = select(a > 7.0f32, 7.0f32, a);
        let l = select(b < -7.0f32, -7.0f32, select(b > 7.0f32, 7.0f32, b));
        h[i as usize] = (g * (1.0f32 / (1.0f32 + f32::exp(-1.702f32 * g)))) * (l + 1.0f32);
    }
}

// The stock expert `add_bias`: the down projection, plus its two split-K partials when d[1] says where
// the second starts, plus the bias.
#[cube(no_debug_symbols)]
fn add_bias(y: &mut [f32], bias: &[f32], d: &[u32], partial: &[f32]) {
    let x = CUBE_POS_X * 32 + UNIT_POS;
    if x < d[0] {
        let i = CUBE_POS_Y * d[0] + x;
        let mut v = y[i as usize];
        if d[1] != 0 {
            v = (v + partial[i as usize]) + partial[(d[1] + i) as usize];
        }
        y[i as usize] = v + bias[x as usize];
    }
}

// The expert steps by index: `activate`, then `add_bias`. Float contraction stays as Metal compiles the
// stock text.
#[cfg(tensil_cubecl)]
pub(super) fn steps_source(kernel: u32) -> Result<CString> {
    let name = match kernel {
        0 => "activate",
        1 => "add_bias",
        _ => return Err(Error::Unsupported("Metal expert step")),
    };
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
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
    if kernel == 0 {
        let (z, bias, width) = (buffer!(f32, 0), buffer!(f32, 1), buffer!(u32, 3));
        let mut h = buffer!(f32, 2);
        activate::expand(scope, &z, &bias, &mut h, &width);
    } else {
        let (bias, d, partial) = (buffer!(f32, 1), buffer!(u32, 2), buffer!(f32, 3));
        let mut y = buffer!(f32, 0);
        add_bias::expand(scope, &mut y, &bias, &d, &partial);
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal expert step"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal expert step source"))
}
