use super::mx::{e2m1, unpack, Quad};
use crate::{Error, Result};
use cubecl_core::{
    self as cubecl,
    cmma::{MatrixIdent, MmaDefinition},
    prelude::*,
    Compiler,
};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

pub(super) type Bf16x4 = Vector<u32, Const<2>>;
type Codes4 = Vector<u16, Const<4>>;

// Staged tile pitch in floats: eight float4 of K and one of padding.
const LD: u32 = 36;

#[cube(no_debug_symbols)]
pub(super) fn put4(tile: &mut Shared<[f32]>, at: u32, v: Quad) {
    #[unroll]
    for e in 0..4usize {
        tile[(at + e as u32) as usize] = v.extract(e);
    }
}

// Four BF16 weights as FP32.
#[cube(no_debug_symbols)]
pub(super) fn widen(pair: Bf16x4) -> Quad {
    let (lo, hi) = (pair.extract(0usize), pair.extract(1usize));
    let mut v = Quad::empty();
    v.insert(0usize, f32::reinterpret(lo << 16));
    v.insert(1usize, f32::reinterpret(lo & 0xffff0000u32));
    v.insert(2usize, f32::reinterpret(hi << 16));
    v.insert(3usize, f32::reinterpret(hi & 0xffff0000u32));
    v
}

// sums[i][j] += a[i] * b[j] for one 8-wide K step, each lane holding two elements of every fragment.
#[cube(no_debug_symbols)]
pub(super) fn tile_mma(
    acc: &mut Array<f32>,
    a: &Array<f32>,
    b: &Array<f32>,
    #[comptime] ni: u32,
    #[comptime] nj: u32,
) {
    let def = MmaDefinition::<f32, f32, f32>::new(8usize, 8usize, 8usize);
    let size!(NA) = def.vector_size(MatrixIdent::A);
    let size!(NB) = def.vector_size(MatrixIdent::B);
    let size!(NC) = def.vector_size(MatrixIdent::Accumulator);
    let na = def.vector_size(MatrixIdent::A);
    let nb = def.vector_size(MatrixIdent::B);
    let nc = def.vector_size(MatrixIdent::Accumulator);
    #[unroll]
    for i in 0..ni {
        #[unroll]
        for j in 0..nj {
            let cell = ((i * nj + j) * 2) as usize;
            let mut ra = Array::<Vector<f32, NA>>::new(def.vectors_per_lane(MatrixIdent::A));
            let mut rb = Array::<Vector<f32, NB>>::new(def.vectors_per_lane(MatrixIdent::B));
            let mut rc =
                Array::<Vector<f32, NC>>::new(def.vectors_per_lane(MatrixIdent::Accumulator));
            #[unroll]
            for v in 0..comptime![2 / na] {
                let mut reg = Vector::empty();
                #[unroll]
                for e in 0..na {
                    reg.insert(e, a[(2 * i) as usize + v * na + e]);
                }
                ra[v] = reg;
            }
            #[unroll]
            for v in 0..comptime![2 / nb] {
                let mut reg = Vector::empty();
                #[unroll]
                for e in 0..nb {
                    reg.insert(e, b[(2 * j) as usize + v * nb + e]);
                }
                rb[v] = reg;
            }
            #[unroll]
            for v in 0..comptime![2 / nc] {
                let mut reg = Vector::empty();
                #[unroll]
                for e in 0..nc {
                    reg.insert(e, acc[cell + v * nc + e]);
                }
                rc[v] = reg;
            }
            let rd = def.execute(&ra, &rb, &rc);
            #[unroll]
            for v in 0..comptime![2 / nc] {
                #[unroll]
                for e in 0..nc {
                    acc[cell + v * nc + e] = rd[v].extract(e);
                }
            }
        }
    }
}

// The stock `project_tile`: 128 threads as 2x2 simdgroups over 32 rows by `cols` outputs, staging eight
// float4 of K per step from FP32, BF16 or MXFP4 weights. With `fused` it writes max(0, y + side); at 32
// columns a three-deep grid splits K and the second and third slices write partial sums to `side`. d
// holds M, K (MXFP4 blocks for `mx`) and N. With `split`, TENSIL_P32_SPLITK's form, each z slice sums its
// share of K into plane z of y.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn run(
    x: &[Quad],
    side: &mut [f32],
    w: &[Quad],
    wb: &[Bf16x4],
    codes: &[u16],
    codes4: &[Codes4],
    scales: &[u8],
    y: &mut [f32],
    d: &[u32],
    table: &mut [f32],
    #[comptime] cols: u32,
    #[comptime] mx: bool,
    #[comptime] group: bool,
    #[comptime] fused: bool,
    #[comptime] bf16: bool,
    #[comptime] split: bool,
    #[comptime] bands: u32,
) {
    let (m, n) = (d[0], d[2]);
    let mut k4 = d[1] / 4;
    if comptime![mx] {
        k4 = d[1] * 8;
    }
    let tid = UNIT_POS;
    let (sg, lane) = (tid / 32, tid % 32);
    let qid = lane / 4;
    let sm = (qid & 4) + (lane / 2) % 4;
    let sn = (qid & 2) * 2 + (lane % 2) * 2;
    let (row, col) = if comptime![bands == 0] {
        (CUBE_POS_Y * 32, CUBE_POS_X * cols)
    } else {
        let tiles = m.div_ceil(32);
        let first = CUBE_POS_X / (bands * tiles) * bands;
        let at = CUBE_POS_X % (bands * tiles);
        let across = u32::min(bands, n / cols - first);
        (at / across * 32, (first + at % across) * cols)
    };
    let mut xs = Shared::<[f32]>::new_slice(comptime![(32 * LD) as usize]);
    let mut ws = Shared::<[f32]>::new_slice(comptime![(cols * LD) as usize]);
    let nj = comptime![cols / 16];
    let mut acc = Array::<f32>::new(comptime![(4 * nj) as usize]);
    #[unroll]
    for e in 0..comptime![4 * nj] {
        acc[e as usize] = f32::reinterpret(0u32);
    }
    let r = (sg / 2) * 16;
    let c = (sg % 2) * comptime![cols / 2];
    let mut begin = 0u32;
    let mut end = k4;
    let mut slice = 0u32;
    if comptime![cols == 32] && CUBE_COUNT_Z == 3 {
        let z = CUBE_POS_Z;
        let groups = d[1] / 3;
        let tail = d[1] % 3;
        begin = 8 * (z * groups + select(z < tail, z, tail));
        end = begin + 8 * (groups + select(z < tail, 1u32, 0u32));
        slice = z;
    }
    if comptime![split] {
        let z = CUBE_POS_Z;
        let steps = k4 / 8;
        let part = steps / CUBE_COUNT_Z;
        let tail = steps % CUBE_COUNT_Z;
        begin = 8 * (z * part + select(z < tail, z, tail));
        end = begin + 8 * (part + select(z < tail, 1u32, 0u32));
    }
    let mut k = begin;
    while k < end {
        if comptime![cols < 64] {
            let (xr, xv) = (tid / 4, 2 * (tid % 4));
            let p = select(row + xr < m, row + xr, m - 1) * k4 + k + xv;
            put4(&mut xs, xr * LD + 4 * xv, x[p as usize]);
            put4(&mut xs, xr * LD + 4 * xv + 4, x[(p + 1) as usize]);
        } else {
            #[unroll]
            for h in 0..2u32 {
                let t = tid + 128 * h;
                let rr = row + t / 8;
                let mut v = Quad::new(0.0f32);
                if rr < m {
                    v = x[(rr * k4 + k + t % 8) as usize];
                }
                put4(&mut xs, (t / 8) * LD + 4 * (t % 8), v);
            }
        }
        if comptime![group] {
            let t = tid * 4;
            let p = (col + t / 8) * k4 + k + t % 8;
            let pack = codes4[(p / 4) as usize];
            let s = f32::reinterpret(u32::cast_from(scales[(p / 8) as usize]) << 23);
            #[unroll]
            for j in 0..4usize {
                let v = unpack(pack.extract(j), s, table);
                put4(&mut ws, (t / 8) * LD + 4 * (t % 8 + j as u32), v);
            }
        } else {
            #[unroll]
            for h in 0..nj {
                let t = tid + 128 * h;
                let p = (col + t / 8) * k4 + k + t % 8;
                let at = (t / 8) * LD + 4 * (t % 8);
                if comptime![mx] {
                    let s = f32::reinterpret(u32::cast_from(scales[(p / 8) as usize]) << 23);
                    put4(&mut ws, at, unpack(codes[p as usize], s, table));
                } else if comptime![bf16] {
                    put4(&mut ws, at, widen(wb[p as usize]));
                } else {
                    put4(&mut ws, at, w[p as usize]);
                }
            }
        }
        sync_cube();
        #[unroll]
        for z in 0..4u32 {
            let mut a = Array::<f32>::new(4usize);
            let mut b = Array::<f32>::new(comptime![(2 * nj) as usize]);
            #[unroll]
            for i in 0..2u32 {
                let at = (r + 8 * i + sm) * LD + 8 * z + sn;
                a[(2 * i) as usize] = xs[at as usize];
                a[(2 * i + 1) as usize] = xs[(at + 1) as usize];
            }
            #[unroll]
            for j in 0..nj {
                let at = (c + 8 * j + sn) * LD + 8 * z + sm;
                b[(2 * j) as usize] = ws[at as usize];
                b[(2 * j + 1) as usize] = ws[(at + LD) as usize];
            }
            tile_mma(&mut acc, &a, &b, 2u32, nj);
        }
        sync_cube();
        k += 8;
    }
    #[unroll]
    for i in 0..2u32 {
        let first = row + r + 8 * i;
        if first + sm < m {
            #[unroll]
            for j in 0..nj {
                let at = (first + sm) * n + col + c + 8 * j + sn;
                let cell = ((i * nj + j) * 2) as usize;
                let (v0, v1) = (acc[cell], acc[cell + 1]);
                if comptime![fused] {
                    y[at as usize] = f32::max(0.0f32, v0 + side[at as usize]);
                    y[(at + 1) as usize] = f32::max(0.0f32, v1 + side[(at + 1) as usize]);
                } else if slice != 0 {
                    let part = (slice - 1) * m * n + at;
                    side[part as usize] = v0;
                    side[(part + 1) as usize] = v1;
                } else if comptime![split] {
                    let part = CUBE_POS_Z * m * n + at;
                    y[part as usize] = v0;
                    y[(part + 1) as usize] = v1;
                } else {
                    y[at as usize] = v0;
                    y[(at + 1) as usize] = v1;
                }
            }
        }
    }
}

#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn tile(
    x: &[Quad],
    side: &mut [f32],
    w: &[Quad],
    wb: &[Bf16x4],
    codes: &[u16],
    codes4: &[Codes4],
    scales: &[u8],
    y: &mut [f32],
    d: &[u32],
    spare: &mut [f32],
    #[comptime] cols: u32,
    #[comptime] mx: bool,
    #[comptime] group: bool,
    #[comptime] fused: bool,
    #[comptime] bf16: bool,
    #[comptime] split: bool,
    #[comptime] bands: u32,
) {
    if comptime![mx] {
        let mut table = e2m1(UNIT_POS);
        run(
            x, side, w, wb, codes, codes4, scales, y, d, &mut table, cols, mx, group, fused, bf16,
            split, bands,
        );
    } else {
        run(
            x, side, w, wb, codes, codes4, scales, y, d, spare, cols, mx, group, fused, bf16,
            split, bands,
        );
    }
}

// TENSIL_P32_SPLITK's bit above the `tileVariant` bits.
pub(super) const SPLIT: u32 = 0x1000;

// Variant bits as `ResidualPlan::tileVariant`: the tile width in the low byte, then MXFP4, grouped MXFP4
// loads, the fused residual and BF16 weights; then SPLIT and the band width in tiles.
pub(super) fn source(variant: u32) -> Result<CString> {
    let cols = variant & 0xff;
    let (mx, group) = (variant & 0x100 != 0, variant & 0x200 != 0);
    let (fused, bf16) = (variant & 0x400 != 0, variant & 0x800 != 0);
    let split = variant & SPLIT != 0;
    let bands = variant >> 13;
    if ![16, 32, 64].contains(&cols)
        || bands > 16
        || (split && bands != 0)
        || ((split || bands != 0) && (cols != 64 || !bf16 || fused))
        || (group && (!mx || cols != 64))
        || (bf16 && mx)
        || (fused && cols == 32)
    {
        return Err(Error::Unsupported("Metal tiled projection variant"));
    }
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("project_tile"),
    );
    let scope = &builder.scope;
    // Every typed weight view reads slot 2; the kernel indexes only the one its variant declares.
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
    let gy = global!(f32, 3);
    let gw = if group {
        global!(Codes4, 2)
    } else if mx {
        global!(u16, 2)
    } else if bf16 {
        global!(Bf16x4, 2)
    } else {
        global!(Quad, 2)
    };
    let gside = if fused || cols == 32 {
        global!(f32, 1)
    } else {
        gy
    };
    let gscales = if mx { global!(u8, 5) } else { gw };
    let x = view!(Quad, global!(Quad, 0));
    let d = view!(u32, global!(u32, 4));
    let (w, wb, codes, codes4) = (
        view!(Quad, gw),
        view!(Bf16x4, gw),
        view!(u16, gw),
        view!(Codes4, gw),
    );
    let scales = view!(u8, gscales);
    let (mut side, mut y, mut spare) = (view!(f32, gside), view!(f32, gy), view!(f32, gy));
    tile::expand(
        scope, &x, &mut side, &w, &wb, &codes, &codes4, &scales, &mut y, &d, &mut spare, cols, mx,
        group, fused, bf16, split, bands,
    );
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal tiled projection"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal tiled projection source"))
}

// Sums the d[1] planes of d[0] values in p into y in plane order; with add[0] set, also writes to out that
// sum plus row e/d[2] of r, whose row stride is d[3].
#[cfg(tensil_cubecl)]
#[cube(no_debug_symbols)]
fn p32_split_sum(p: &[f32], r: &[f32], y: &mut [f32], d: &[u32], add: &[u32], out: &mut [f32]) {
    let len = d[0];
    let e = CUBE_POS_X * 256 + UNIT_POS;
    if e < len {
        let mut v = p[e as usize];
        for z in 1..d[1] {
            v += p[(z * len + e) as usize];
        }
        y[e as usize] = v;
        if add[0] != 0 {
            out[e as usize] = r[(e / d[2] * d[3] + e % d[2]) as usize] + v;
        }
    }
}

#[cfg(tensil_cubecl)]
pub(super) fn split_sum_source() -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(256).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("p32_split_sum"),
    );
    let scope = &builder.scope;
    macro_rules! view {
        ($ty:ty, $slot:literal) => {
            slice::from_raw_parts::<$ty>(
                scope,
                scope.global($slot, None, <$ty>::__expand_as_type(scope)),
                0usize.into_expand(scope),
                usize::MAX.into_expand(scope),
            )
        };
    }
    let (mut y, mut out) = (view!(f32, 3), view!(f32, 6));
    p32_split_sum::expand(
        scope,
        &view!(f32, 0),
        &view!(f32, 1),
        &mut y,
        &view!(u32, 4),
        &view!(u32, 5),
        &mut out,
    );
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal split-K sum"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal split-K sum source"))
}
