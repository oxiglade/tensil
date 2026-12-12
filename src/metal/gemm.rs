use super::mx::Quad;
use super::{fp::multiply, gate::gated};
use crate::{Error, Result};
use cubecl_core::{
    self as cubecl,
    cmma::{self, MatrixIdent, MatrixLayout, MmaDefinition},
    prelude::*,
    Compiler,
};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// Tile pitches in BF16 elements: the unsplit kernel stages 16-wide K slabs, the split one 64-wide,
// each padded by 8.
const LDS: u32 = 24;
const LDK: u32 = 72;
// Words of the split kernel's BF16 x, weight and second weight tiles.
const A_WORDS: u32 = 3 * 32 * LDK / 2;

#[cube(no_debug_symbols)]
fn round_bf16(v: f32) -> u32 {
    let u = u32::reinterpret(v);
    select(
        v.is_nan(),
        (u >> 16) | 0x40,
        (u + 0x7fff + ((u >> 16) & 1)) >> 16,
    )
}

// With `exact`, as FP32 outputs need, the product keeps subnormal operands that the GPU's multiply flushes.
#[cube(no_debug_symbols)]
fn silu_mul(g: f32, u: f32, #[comptime] exact: bool) -> f32 {
    if comptime![exact] {
        multiply(gated(g, g), u)
    } else {
        gated(g, g) * u
    }
}

// The BF16 element `at` of a tile staged as packed pairs.
#[cube(no_debug_symbols)]
fn tile_value(tile: &Shared<[u32]>, at: u32) -> f32 {
    let half = (tile[(at / 2) as usize] >> ((at % 2) * 16)) & 0xffff;
    f32::reinterpret(half << 16)
}

// Eight BF16 values of row `row` of x from column `k` into the tile at element `at`; rows past M
// stage zeros. FP32 x rounds to BF16 here, unless `af32` stages it as one FP32 word per element.
#[cube(no_debug_symbols)]
fn stage_x(
    tile: &mut Shared<[u32]>,
    at: u32,
    x: &[u32],
    row: u32,
    d: &[u32],
    k: u32,
    #[comptime] xb: bool,
    #[comptime] af32: bool,
) {
    let (m, kk) = (d[0], d[1]);
    if comptime![af32] {
        #[unroll]
        for p in 0..8u32 {
            let mut word = 0u32;
            if row < m {
                word = x[(row * kk + k + p) as usize];
            }
            tile[(at + p) as usize] = word;
        }
    } else {
        #[unroll]
        for p in 0..4u32 {
            let mut word = 0u32;
            if row < m {
                if comptime![xb] {
                    word = x[((row * kk + k) / 2 + p) as usize];
                } else {
                    let lo = f32::reinterpret(x[(row * kk + k + 2 * p) as usize]);
                    let hi = f32::reinterpret(x[(row * kk + k + 2 * p + 1) as usize]);
                    word = round_bf16(lo) | (round_bf16(hi) << 16);
                }
            }
            tile[(at / 2 + p) as usize] = word;
        }
    }
}

// Eight BF16 weights of row `col` from column `k` into the tile at element `at`, as packed pairs or,
// with `wide`, widened to one FP32 word per element.
#[cube(no_debug_symbols)]
fn stage_w(
    tile: &mut Shared<[u32]>,
    at: u32,
    w: &[u32],
    col: u32,
    kk: u32,
    k: u32,
    #[comptime] wide: bool,
) {
    #[unroll]
    for p in 0..4u32 {
        let pair = w[((col * kk + k) / 2 + p) as usize];
        if comptime![wide] {
            tile[(at + 2 * p) as usize] = pair << 16;
            tile[(at + 2 * p + 1) as usize] = pair & 0xffff0000;
        } else {
            tile[(at / 2 + p) as usize] = pair;
        }
    }
}

// The multi kernel's weights for projection `which`.
#[cube(no_debug_symbols)]
fn stage_w_of(
    tile: &mut Shared<[u32]>,
    at: u32,
    w: &[u32],
    wb: &[u32],
    wc: &[u32],
    which: u32,
    col: u32,
    kk: u32,
    k: u32,
    #[comptime] wide: bool,
) {
    if which == 0 {
        stage_w(tile, at, w, col, kk, k, wide);
    } else if which == 1 {
        stage_w(tile, at, wb, col, kk, k, wide);
    } else {
        stage_w(tile, at, wc, col, kk, k, wide);
    }
}

// c[i][j] += a[i] · b[j] for one simdgroup's T×T fragments spaced by `stride`, over one 16-wide K
// slab of tiles with pitch `ld`, as the stock `tile_mma`. Fragment (i, j) keeps its two cells at
// acc[(i*T + j)*2 ..]. `af32` and `bf32` read a tile staged as FP32 words.
#[cube(no_debug_symbols)]
fn tile_mma(
    acc: &mut Array<f32>,
    a_tile: &Shared<[u32]>,
    b_tile: &Shared<[u32]>,
    a_at: u32,
    b_at: u32,
    sm: u32,
    sn: u32,
    #[comptime] t: u32,
    #[comptime] stride: u32,
    #[comptime] ld: u32,
    #[comptime] af32: bool,
    #[comptime] bf32: bool,
) {
    let def = MmaDefinition::<f32, f32, f32>::new(8usize, 8usize, 8usize);
    let size!(NA) = def.vector_size(MatrixIdent::A);
    let size!(NB) = def.vector_size(MatrixIdent::B);
    let size!(NC) = def.vector_size(MatrixIdent::Accumulator);
    let na = def.vector_size(MatrixIdent::A);
    let nb = def.vector_size(MatrixIdent::B);
    let nc = def.vector_size(MatrixIdent::Accumulator);
    #[unroll]
    for kk in 0..2u32 {
        let mut a = Array::<f32>::new(comptime![2 * t as usize]);
        let mut b = Array::<f32>::new(comptime![2 * t as usize]);
        #[unroll]
        for i in 0..t {
            let at = a_at + (stride * i + sm) * ld + 8 * kk + sn;
            if comptime![af32] {
                a[(2 * i) as usize] = f32::reinterpret(a_tile[at as usize]);
                a[(2 * i + 1) as usize] = f32::reinterpret(a_tile[(at + 1) as usize]);
            } else {
                a[(2 * i) as usize] = tile_value(a_tile, at);
                a[(2 * i + 1) as usize] = tile_value(a_tile, at + 1);
            }
            let at = b_at + (stride * i + sn) * ld + 8 * kk + sm;
            if comptime![bf32] {
                b[(2 * i) as usize] = f32::reinterpret(b_tile[at as usize]);
                b[(2 * i + 1) as usize] = f32::reinterpret(b_tile[(at + ld) as usize]);
            } else {
                b[(2 * i) as usize] = tile_value(b_tile, at);
                b[(2 * i + 1) as usize] = tile_value(b_tile, at + ld);
            }
        }
        #[unroll]
        for i in 0..t {
            #[unroll]
            for j in 0..t {
                let cell = ((i * t + j) * 2) as usize;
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
}

// Adds simdgroups 1-3's tiles into simdgroup 0's in a fixed order, through `mem` reused as floats.
#[cube(no_debug_symbols)]
fn reduce_split(acc: &mut Array<f32>, mem: &mut Shared<[u32]>, sg: u32, lane: u32) {
    sync_cube();
    if sg != 0 {
        #[unroll]
        for i in 0..32u32 {
            let cell = (((i / 8) * 4 + (i / 2) % 4) * 2 + i % 2) as usize;
            mem[(((sg - 1) * 32 + i) * 32 + lane) as usize] = u32::reinterpret(acc[cell]);
        }
    }
    sync_cube();
    if sg == 0 {
        #[unroll]
        for i in 0..32u32 {
            let cell = (((i / 8) * 4 + (i / 2) % 4) * 2 + i % 2) as usize;
            let p0 = f32::reinterpret(mem[(i * 32 + lane) as usize]);
            let p1 = f32::reinterpret(mem[((32 + i) * 32 + lane) as usize]);
            let p2 = f32::reinterpret(mem[((64 + i) * 32 + lane) as usize]);
            acc[cell] += (p0 + p1) + p2;
        }
    }
}

#[cube(no_debug_symbols)]
fn bias_of(bq: &[u32], bk: &[u32], bv: &[u32], which: u32, at: u32) -> f32 {
    let bits = if which == 0 {
        bq[at as usize]
    } else if which == 1 {
        bk[at as usize]
    } else {
        bv[at as usize]
    };
    f32::reinterpret(bits)
}

// Row `rr`'s two adjacent outputs at column `ca` of projection `which` and their partners 64 columns
// on, as the stock `post_qkv` makes them: the bias, then for Q and K (`which` 0 and 1) RoPE by the
// row's 2x2 rotations, each product added to 0 as stock does; V takes the bias alone.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn put_rope(
    y: &mut [u32],
    yb: &mut [u32],
    yc: &mut [u32],
    bq: &[u32],
    bk: &[u32],
    bv: &[u32],
    rot: &[u32],
    which: u32,
    n: u32,
    rr: u32,
    ca: u32,
    ga0: f32,
    ga1: f32,
    gb0: f32,
    gb1: f32,
) {
    let a0 = ga0 + bias_of(bq, bk, bv, which, ca);
    let a1 = ga1 + bias_of(bq, bk, bv, which, ca + 1);
    let b0 = gb0 + bias_of(bq, bk, bv, which, ca + 64);
    let b1 = gb1 + bias_of(bq, bk, bv, which, ca + 65);
    let at = rr * n + ca;
    if which == 2 {
        put_of(y, yb, yc, which, at, a0, a1, false);
        put_of(y, yb, yc, which, at + 64, b0, b1, false);
    } else {
        let m = rr * 256 + (ca % 128) * 4;
        let mut r = Array::<f32>::new(8usize);
        #[unroll]
        for i in 0..8u32 {
            r[i as usize] = f32::reinterpret(rot[(m + i) as usize]);
        }
        let o0 = (0.0 + r[0] * a0) + (0.0 + r[1] * b0);
        let p0 = (0.0 + r[2] * a0) + (0.0 + r[3] * b0);
        let o1 = (0.0 + r[4] * a1) + (0.0 + r[5] * b1);
        let p1 = (0.0 + r[6] * a1) + (0.0 + r[7] * b1);
        put_of(y, yb, yc, which, at, o0, o1, false);
        put_of(y, yb, yc, which, at + 64, p0, p1, false);
    }
}

// Two adjacent outputs at `at`, as FP32 or, for a BF16 SwiGLU, as one BF16 pair.
#[cube(no_debug_symbols)]
pub(super) fn put(y: &mut [u32], at: u32, v0: f32, v1: f32, #[comptime] bf16: bool) {
    if comptime![bf16] {
        y[(at / 2) as usize] = round_bf16(v0) | (round_bf16(v1) << 16);
    } else {
        y[at as usize] = u32::reinterpret(v0);
        y[(at + 1) as usize] = u32::reinterpret(v1);
    }
}

#[cube(no_debug_symbols)]
fn put_of(
    y: &mut [u32],
    yb: &mut [u32],
    yc: &mut [u32],
    which: u32,
    at: u32,
    v0: f32,
    v1: f32,
    #[comptime] bf16: bool,
) {
    if which == 0 {
        put(y, at, v0, v1, bf16);
    } else if which == 1 {
        put(yb, at, v0, v1, bf16);
    } else {
        put(yc, at, v0, v1, bf16);
    }
}

// Words `at` to `at + 3` of `src` into `dst` from `to`; `at` is a multiple of 4.
#[cube(no_debug_symbols)]
fn quad_into(dst: &mut Array<u32>, to: u32, src: &[u32], at: u32) {
    let q = src.as_vectorized().with_vector_size::<Const<4>>()[(at / 4) as usize];
    #[unroll]
    for p in 0..4u32 {
        dst[(to + p) as usize] = q.extract(p as usize);
    }
}

// As quad_into, from projection `which`'s weights, reading only that buffer.
#[cube(no_debug_symbols)]
fn quad_of(dst: &mut Array<u32>, to: u32, w: &[u32], wb: &[u32], wc: &[u32], which: u32, at: u32) {
    if which == 0 {
        quad_into(dst, to, w, at);
    } else if which == 1 {
        quad_into(dst, to, wb, at);
    } else {
        quad_into(dst, to, wc, at);
    }
}

// The split kernel's global words for one 64-wide K slab from column `k`: per half `h`, eight words of
// x (four with `xb`), four of the weights and four of the second weights (SwiGLU's up or RoPE's paired
// rows), as stage_x and stage_w read them. They are held in registers so the next slab loads while
// this one multiplies. K is a multiple of 64, so every read is four aligned words.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn load_slab(
    xr: &mut Array<u32>,
    wr: &mut Array<u32>,
    w2r: &mut Array<u32>,
    x: &[u32],
    w: &[u32],
    w2: &[u32],
    wb: &[u32],
    wc: &[u32],
    d: &[u32],
    which: u32,
    row: u32,
    col: u32,
    k: u32,
    #[comptime] swiglu: bool,
    #[comptime] xb: bool,
    #[comptime] rope: bool,
) {
    let (m, kk) = (d[0], d[1]);
    let tid = UNIT_POS;
    let xq = x.as_vectorized().with_vector_size::<Const<4>>();
    #[unroll]
    for h in 0..2u32 {
        let (rr, v) = (tid / 8 + 16 * h, 8 * (tid % 8));
        let mut lo = Vector::<u32, Const<4>>::empty();
        let mut hi = Vector::<u32, Const<4>>::empty();
        #[unroll]
        for e in 0..4usize {
            lo.insert(e, 0u32);
            hi.insert(e, 0u32);
        }
        if row + rr < m {
            if comptime![xb] {
                lo = xq[(((row + rr) * kk + k + v) / 8) as usize];
            } else {
                let at = ((row + rr) * kk + k + v) / 4;
                lo = xq[at as usize];
                hi = xq[(at + 1) as usize];
            }
        }
        quad_of(wr, 4 * h, w, wb, wc, which, ((col + rr) * kk + k + v) / 2);
        if comptime![swiglu] {
            quad_into(w2r, 4 * h, w2, ((col + rr) * kk + k + v) / 2);
        }
        if comptime![rope] {
            quad_of(
                w2r,
                4 * h,
                w,
                wb,
                wc,
                which,
                ((col + 64 + rr) * kk + k + v) / 2,
            );
        }
        #[unroll]
        for p in 0..4u32 {
            xr[(8 * h + p) as usize] = lo.extract(p as usize);
            xr[(8 * h + 4 + p) as usize] = hi.extract(p as usize);
        }
    }
}

// Writes load_slab's words into the tiles where stage_x and stage_w put them.
#[cube(no_debug_symbols)]
fn store_slab(
    mem: &mut Shared<[u32]>,
    xr: &Array<u32>,
    wr: &Array<u32>,
    w2r: &Array<u32>,
    #[comptime] second: bool,
    #[comptime] xb: bool,
    #[comptime] af32: bool,
) {
    let tid = UNIT_POS;
    #[unroll]
    for h in 0..2u32 {
        let (rr, v) = (tid / 8 + 16 * h, 8 * (tid % 8));
        if comptime![af32] {
            #[unroll]
            for p in 0..8u32 {
                mem[(A_WORDS + rr * LDK + v + p) as usize] = xr[(8 * h + p) as usize];
            }
        } else {
            #[unroll]
            for p in 0..4u32 {
                let mut word = xr[(8 * h + p) as usize];
                if !comptime![xb] {
                    let lo = f32::reinterpret(xr[(8 * h + 2 * p) as usize]);
                    let hi = f32::reinterpret(xr[(8 * h + 2 * p + 1) as usize]);
                    word = round_bf16(lo) | (round_bf16(hi) << 16);
                }
                mem[((rr * LDK + v) / 2 + p) as usize] = word;
            }
        }
        #[unroll]
        for p in 0..4u32 {
            mem[(((32 + rr) * LDK + v) / 2 + p) as usize] = wr[(4 * h + p) as usize];
            if comptime![second] {
                mem[(((64 + rr) * LDK + v) / 2 + p) as usize] = w2r[(4 * h + p) as usize];
            }
        }
    }
}

// The stock `gemm_bf16` simdgroup-matrix path: 128 threads as 2x2 simdgroups over a 64x64 tile (32
// wide for SwiGLU, whose B tile stacks gate rows over up rows), or with `split` four simdgroups that
// each sum a quarter of every 64-wide K slab of one 32x32 tile. d holds M, K, N. With `af32`, x stays
// FP32 in its own A tile instead of rounding to BF16. With `rope`, a multi tile holds columns 64 apart, a 32-wide half of a 128-wide head and its partners,
// and its epilogue is `post_qkv`'s, with biases bq, bk and bv and rotations rot.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemm(
    x: &[u32],
    w: &[u32],
    y: &mut [u32],
    d: &[u32],
    w2: &[u32],
    wb: &[u32],
    wc: &[u32],
    yb: &mut [u32],
    yc: &mut [u32],
    seg: &[u32],
    r: &[u32],
    bq: &[u32],
    bk: &[u32],
    bv: &[u32],
    rot: &[u32],
    #[comptime] split: bool,
    #[comptime] swiglu: bool,
    #[comptime] multi: bool,
    #[comptime] residual: bool,
    #[comptime] xb: bool,
    #[comptime] af32: bool,
    #[comptime] rope: bool,
    #[comptime] splitk: bool,
) {
    let (m, kk) = (d[0], d[1]);
    let mut n = d[2];
    let mut gx = CUBE_POS_X;
    let mut which = 0u32;
    if comptime![multi] && gx >= seg[0] {
        gx -= seg[0];
        if gx >= seg[1] {
            gx -= seg[1];
            which = 2;
            n = seg[3];
        } else {
            which = 1;
            n = seg[2];
        }
    }
    let tid = UNIT_POS;
    let (sg, lane) = (tid / 32, tid % 32);
    let qid = lane / 4;
    let sm = (qid & 4) + (lane / 2) % 4;
    let sn = (qid & 2) * 2 + (lane % 2) * 2;
    let bf16_out = comptime![xb && swiglu];
    let mut c = Array::<f32>::new(32usize);
    let mut c2 = Array::<f32>::new(32usize);
    #[unroll]
    for e in 0..32usize {
        c[e] = f32::reinterpret(0u32);
        c2[e] = f32::reinterpret(0u32);
    }
    if comptime![split] {
        // With af32, x's FP32 words follow the BF16 tiles, from word A_WORDS.
        let mut mem = Shared::<[u32]>::new_slice(comptime![if af32 {
            (A_WORDS + 32 * LDK) as usize
        } else {
            A_WORDS as usize
        }]);
        let row = CUBE_POS_Y * 32;
        let col = if comptime![rope] {
            (gx / 2) * 128 + (gx % 2) * 32
        } else {
            gx * 32
        };
        // With `splitk`, CUBE_POS_Z sums only its d[3] columns of K.
        let mut k = 0u32;
        let mut end = kk;
        if comptime![splitk] {
            k = CUBE_POS_Z * d[3];
            end = u32::min(kk, k + d[3]);
        }
        let mut xr = Array::<u32>::new(16usize);
        let mut wr = Array::<u32>::new(8usize);
        let mut w2r = Array::<u32>::new(8usize);
        if k < end {
            load_slab(
                &mut xr, &mut wr, &mut w2r, x, w, w2, wb, wc, d, which, row, col, k, swiglu, xb,
                rope,
            );
        }
        while k < end {
            sync_cube();
            store_slab(
                &mut mem,
                &xr,
                &wr,
                &w2r,
                comptime![swiglu || rope],
                xb,
                af32,
            );
            sync_cube();
            if k + 64 < end {
                load_slab(
                    &mut xr,
                    &mut wr,
                    &mut w2r,
                    x,
                    w,
                    w2,
                    wb,
                    wc,
                    d,
                    which,
                    row,
                    col,
                    k + 64,
                    swiglu,
                    xb,
                    rope,
                );
            }
            if comptime![af32] {
                tile_mma(
                    &mut c,
                    &mem,
                    &mem,
                    A_WORDS + 16 * sg,
                    32 * LDK + 16 * sg,
                    sm,
                    sn,
                    4u32,
                    8u32,
                    LDK,
                    af32,
                    false,
                );
            } else {
                tile_mma(
                    &mut c,
                    &mem,
                    &mem,
                    16 * sg,
                    32 * LDK + 16 * sg,
                    sm,
                    sn,
                    4u32,
                    8u32,
                    LDK,
                    af32,
                    false,
                );
            }
            if comptime![swiglu || rope] {
                if comptime![af32] {
                    tile_mma(
                        &mut c2,
                        &mem,
                        &mem,
                        A_WORDS + 16 * sg,
                        64 * LDK + 16 * sg,
                        sm,
                        sn,
                        4u32,
                        8u32,
                        LDK,
                        af32,
                        false,
                    );
                } else {
                    tile_mma(
                        &mut c2,
                        &mem,
                        &mem,
                        16 * sg,
                        64 * LDK + 16 * sg,
                        sm,
                        sn,
                        4u32,
                        8u32,
                        LDK,
                        af32,
                        false,
                    );
                }
            }
            k += 64;
        }
        reduce_split(&mut c, &mut mem, sg, lane);
        if comptime![swiglu || rope] {
            reduce_split(&mut c2, &mut mem, sg, lane);
        }
        if sg == 0 {
            #[unroll]
            for i in 0..4u32 {
                let rr = row + sm + 8 * i;
                if comptime![rope] {
                    if rr < m {
                        #[unroll]
                        for j in 0..4u32 {
                            let cell = ((i * 4 + j) * 2) as usize;
                            put_rope(
                                y,
                                yb,
                                yc,
                                bq,
                                bk,
                                bv,
                                rot,
                                which,
                                n,
                                rr,
                                col + sn + 8 * j,
                                c[cell],
                                c[cell + 1],
                                c2[cell],
                                c2[cell + 1],
                            );
                        }
                    }
                } else if rr < m {
                    #[unroll]
                    for j in 0..4u32 {
                        let cell = ((i * 4 + j) * 2) as usize;
                        let mut v0 = c[cell];
                        let mut v1 = c[cell + 1];
                        if comptime![swiglu] {
                            v0 = silu_mul(v0, c2[cell], af32);
                            v1 = silu_mul(v1, c2[cell + 1], af32);
                        }
                        let at = rr * n + col + sn + 8 * j;
                        if comptime![splitk] {
                            put(y, CUBE_POS_Z * m * n + at, v0, v1, false);
                        } else {
                            if comptime![residual] {
                                v0 += f32::reinterpret(r[at as usize]);
                                v1 += f32::reinterpret(r[(at + 1) as usize]);
                            }
                            put_of(y, yb, yc, which, at, v0, v1, bf16_out);
                        }
                    }
                }
            }
        }
    } else if comptime![af32 && !multi] {
        // FP32 x and widened weights staged as floats, so each fragment comes in with one
        // simdgroup_load and its x and weights come from global memory four words at a time. Each
        // output still sums its K slabs in the same order as the gathered tile below.
        let mut a_tile = Shared::<[f32]>::new_slice(comptime![(64 * LDS) as usize]);
        let mut b_tile = Shared::<[f32]>::new_slice(comptime![(64 * LDS) as usize]);
        let mut out = Shared::<[f32]>::new_slice(512usize);
        let (tm, tn) = (8 * (sg / 2), 8 * (sg % 2));
        let (bi, bj) = (tid / 2, 8 * (tid % 2));
        // The grid runs rows fastest, so neighbouring threadgroups share a weight tile.
        let (gx, row) = (CUBE_POS_Y, CUBE_POS_X * 64);
        let col = if comptime![swiglu] { gx * 32 } else { gx * 64 };
        let (xq, wq, w2q) = (
            x.as_vectorized().with_vector_size::<Const<4>>(),
            w.as_vectorized().with_vector_size::<Const<4>>(),
            w2.as_vectorized().with_vector_size::<Const<4>>(),
        );
        let mut wrow = col + bi;
        let mut second = false;
        if comptime![swiglu] {
            second = bi >= 32;
            wrow = select(second, col + bi - 32, col + bi);
        }
        let mut acc = Sequence::<cmma::Matrix<f32>>::new();
        #[unroll]
        for _f in 0..16u32 {
            acc.push(cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                8usize,
                8usize,
                8usize,
                MatrixLayout::Undefined,
                0.0f32,
            ));
        }
        // Each thread's x and weight words for the next K slab load before this slab's fragments
        // multiply, and go into the tiles after the next barrier.
        let mut x0 = Vector::<u32, Const<4>>::empty();
        let mut x1 = Vector::<u32, Const<4>>::empty();
        #[unroll]
        for e in 0..4usize {
            x0.insert(e, 0u32);
            x1.insert(e, 0u32);
        }
        let xa = ((row + bi) * kk + bj) / 4;
        let wa = ((wrow * kk + bj) / 8) as usize;
        if row + bi < m {
            x0 = xq[xa as usize];
            x1 = xq[(xa + 1) as usize];
        }
        let mut pairs = wq[wa];
        if comptime![swiglu] {
            if second {
                pairs = w2q[wa];
            }
        }
        let mut k = 0u32;
        while k < kk {
            sync_cube();
            #[unroll]
            for e in 0..4u32 {
                a_tile[(bi * LDS + bj + e) as usize] = f32::reinterpret(x0.extract(e as usize));
                a_tile[(bi * LDS + bj + 4 + e) as usize] = f32::reinterpret(x1.extract(e as usize));
            }
            #[unroll]
            for p in 0..4u32 {
                let pair = pairs.extract(p as usize);
                b_tile[(bi * LDS + bj + 2 * p) as usize] = f32::reinterpret(pair << 16);
                b_tile[(bi * LDS + bj + 2 * p + 1) as usize] = f32::reinterpret(pair & 0xffff0000);
            }
            sync_cube();
            if k + 16 < kk {
                if row + bi < m {
                    x0 = xq[(xa + (k + 16) / 4) as usize];
                    x1 = xq[(xa + (k + 16) / 4 + 1) as usize];
                }
                let at = wa + ((k + 16) / 8) as usize;
                pairs = wq[at];
                if comptime![swiglu] {
                    if second {
                        pairs = w2q[at];
                    }
                }
            }
            #[unroll]
            for h in 0..2u32 {
                #[unroll]
                for i in 0..4u32 {
                    let mut a = unsafe {
                        cmma::Matrix::<f32>::uninitialized(
                            MatrixIdent::A,
                            8usize,
                            8usize,
                            8usize,
                            MatrixLayout::RowMajor,
                        )
                    };
                    let at = ((tm + 16 * i) * LDS + 8 * h) as usize;
                    cmma::load(&mut a, a_tile.slice(at, at + (7 * LDS + 8) as usize), LDS);
                    #[unroll]
                    for j in 0..4u32 {
                        let mut b = unsafe {
                            cmma::Matrix::<f32>::uninitialized(
                                MatrixIdent::B,
                                8usize,
                                8usize,
                                8usize,
                                MatrixLayout::ColMajor,
                            )
                        };
                        let bt = ((tn + 16 * j) * LDS + 8 * h) as usize;
                        cmma::load(&mut b, b_tile.slice(bt, bt + (7 * LDS + 8) as usize), LDS);
                        let c = acc.index(comptime![(i * 4 + j) as usize]);
                        cmma::execute(&a, &b, c, c);
                    }
                }
            }
            k += 16;
        }
        // Each simdgroup passes its fragments through its own 64 floats of `out` (128 for SwiGLU's
        // gate and up), read back in the gathered tile's cell order.
        let slot = sg * 128;
        #[unroll]
        for i in 0..4u32 {
            let rr = row + tm + sm + 16 * i;
            #[unroll]
            for j in 0..comptime![if swiglu { 2u32 } else { 4u32 }] {
                sync_plane();
                cmma::store(
                    out.slice_mut(slot as usize, (slot + 64) as usize),
                    acc.index(comptime![(i * 4 + j) as usize]),
                    8u32,
                    MatrixLayout::RowMajor,
                );
                if comptime![swiglu] {
                    cmma::store(
                        out.slice_mut((slot + 64) as usize, (slot + 128) as usize),
                        acc.index(comptime![(i * 4 + j + 2) as usize]),
                        8u32,
                        MatrixLayout::RowMajor,
                    );
                }
                sync_plane();
                let e = slot + sm * 8 + sn;
                let mut v0 = out[e as usize];
                let mut v1 = out[(e + 1) as usize];
                let at = rr * n + col + tn + sn + 16 * j;
                if comptime![swiglu] {
                    v0 = silu_mul(v0, out[(e + 64) as usize], af32);
                    v1 = silu_mul(v1, out[(e + 65) as usize], af32);
                }
                if rr < m {
                    if comptime![residual] {
                        v0 += f32::reinterpret(r[at as usize]);
                        v1 += f32::reinterpret(r[(at + 1) as usize]);
                    }
                    put(y, at, v0, v1, false);
                }
            }
        }
    } else {
        let mut a_tile = Shared::<[u32]>::new_slice(comptime![if af32 {
            (64 * LDS) as usize
        } else {
            (64 * LDS / 2) as usize
        }]);
        let mut b_tile = Shared::<[u32]>::new_slice(comptime![if af32 {
            (64 * LDS) as usize
        } else {
            (64 * LDS / 2) as usize
        }]);
        let (tm, tn) = (8 * (sg / 2), 8 * (sg % 2));
        let (bi, bj) = (tid / 2, 8 * (tid % 2));
        let row = CUBE_POS_Y * 64;
        let col = if comptime![rope] {
            (gx / 2) * 128 + (gx % 2) * 32
        } else if comptime![swiglu] {
            gx * 32
        } else {
            gx * 64
        };
        let mut k = 0u32;
        while k < kk {
            sync_cube();
            stage_x(&mut a_tile, bi * LDS + bj, x, row + bi, d, k + bj, xb, af32);
            if comptime![rope] {
                let at = select(bi < 32, col + bi, col + 32 + bi);
                stage_w_of(
                    &mut b_tile,
                    bi * LDS + bj,
                    w,
                    wb,
                    wc,
                    which,
                    at,
                    kk,
                    k + bj,
                    af32,
                );
            } else if comptime![swiglu] {
                if bi < 32 {
                    stage_w(&mut b_tile, bi * LDS + bj, w, col + bi, kk, k + bj, af32);
                } else {
                    stage_w(
                        &mut b_tile,
                        bi * LDS + bj,
                        w2,
                        col + bi - 32,
                        kk,
                        k + bj,
                        af32,
                    );
                }
            } else {
                stage_w_of(
                    &mut b_tile,
                    bi * LDS + bj,
                    w,
                    wb,
                    wc,
                    which,
                    col + bi,
                    kk,
                    k + bj,
                    af32,
                );
            }
            sync_cube();
            tile_mma(
                &mut c,
                &a_tile,
                &b_tile,
                tm * LDS,
                tn * LDS,
                sm,
                sn,
                4u32,
                16u32,
                LDS,
                af32,
                af32,
            );
            k += 16;
        }
        #[unroll]
        for i in 0..4u32 {
            let rr = row + tm + sm + 16 * i;
            if comptime![rope] {
                if rr < m {
                    #[unroll]
                    for j in 0..2u32 {
                        let a = ((i * 4 + j) * 2) as usize;
                        let b = ((i * 4 + j + 2) * 2) as usize;
                        put_rope(
                            y,
                            yb,
                            yc,
                            bq,
                            bk,
                            bv,
                            rot,
                            which,
                            n,
                            rr,
                            col + tn + sn + 16 * j,
                            c[a],
                            c[a + 1],
                            c[b],
                            c[b + 1],
                        );
                    }
                }
            } else if rr < m {
                if comptime![swiglu] {
                    #[unroll]
                    for j in 0..2u32 {
                        let g = ((i * 4 + j) * 2) as usize;
                        let u = ((i * 4 + j + 2) * 2) as usize;
                        let at = rr * n + col + tn + sn + 16 * j;
                        let v0 = silu_mul(c[g], c[u], af32);
                        let v1 = silu_mul(c[g + 1], c[u + 1], af32);
                        put(y, at, v0, v1, bf16_out);
                    }
                } else {
                    #[unroll]
                    for j in 0..4u32 {
                        let cell = ((i * 4 + j) * 2) as usize;
                        let mut v0 = c[cell];
                        let mut v1 = c[cell + 1];
                        let at = rr * n + col + tn + sn + 16 * j;
                        if comptime![residual] {
                            v0 += f32::reinterpret(r[at as usize]);
                            v1 += f32::reinterpret(r[(at + 1) as usize]);
                        }
                        put_of(y, yb, yc, which, at, v0, v1, false);
                    }
                }
            }
        }
    }
}

pub(super) const VARIANTS: u32 = 14;
pub(super) const F32_VARIANTS: u32 = 10;

// Variant order as the stock `makeBf16Gemm`: plain, SwiGLU, multi and residual, then BF16-x SwiGLU,
// multi and residual, each unsplit (even) and split (odd). The F32_VARIANTS after them repeat plain,
// SwiGLU, multi and residual with FP32 x, then RoPE multi. SPLITK, the last, is the split FP32-x plain
// tile summing one part of K into its own plane of y, for `splitk_sum`.
pub(super) const SPLITK: u32 = VARIANTS + F32_VARIANTS;

pub(super) fn source(variant: u32) -> Result<CString> {
    if variant > SPLITK {
        return Err(Error::Unsupported("Metal BF16 GEMM variant"));
    }
    let (af32, splitk) = (variant >= VARIANTS, variant == SPLITK);
    let kind = if splitk {
        0
    } else if af32 {
        (variant - VARIANTS) / 2
    } else if variant < 8 {
        variant / 2
    } else {
        variant / 2 - 3
    };
    let (split, xb) = (splitk || variant & 1 != 0, (8..VARIANTS).contains(&variant));
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("gemm_bf16"),
    );
    let scope = &builder.scope;
    let global = |slot| scope.global(slot, None, <u32>::__expand_as_type(scope));
    let view = |global| {
        slice::from_raw_parts::<u32>(
            scope,
            global,
            0usize.into_expand(scope),
            usize::MAX.into_expand(scope),
        )
    };
    let (swiglu, multi) = (kind == 1, kind == 2 || kind == 4);
    let (residual, rope) = (kind == 3, kind == 4);
    let (gx, gw, gy, gd) = (global(0), global(2), global(3), global(4));
    let gw2 = if swiglu { global(5) } else { gw };
    let (gwb, gwc, gseg) = if multi {
        (global(6), global(7), global(10))
    } else {
        (gw, gw, gd)
    };
    let (gyb, gyc) = if multi {
        (global(8), global(9))
    } else {
        (gy, gy)
    };
    let gr = if residual { global(11) } else { gw };
    let (x, w, d, w2) = (view(gx), view(gw), view(gd), view(gw2));
    let (wb, wc, seg, r) = (view(gwb), view(gwc), view(gseg), view(gr));
    let (mut y, mut yb, mut yc) = (view(gy), view(gyb), view(gyc));
    let rope_views = |slot| view(if rope { global(slot) } else { gw });
    let (bq, bk, bv, rot) = (
        rope_views(14),
        rope_views(15),
        rope_views(16),
        rope_views(17),
    );
    gemm::expand(
        scope, &x, &w, &mut y, &d, &w2, &wb, &wc, &mut yb, &mut yc, &seg, &r, &bq, &bk, &bv, &rot,
        split, swiglu, multi, residual, xb, af32, rope, splitk,
    );
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal BF16 GEMM"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal BF16 GEMM source"))
}

#[cube(no_debug_symbols)]
fn copy4(src: &[Quad], dst: &mut [Quad]) {
    dst[ABSOLUTE_POS_X as usize] = src[ABSOLUTE_POS_X as usize];
}

// The stock `copy4`, which moves a SwiGLU product staged in the spare buffer into the output it aliases.
pub(super) fn copy_source() -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(256).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_debug_info()
        .kernel_name("copy4"),
    );
    let scope = &builder.scope;
    let view = |slot| {
        slice::from_raw_parts::<Quad>(
            scope,
            scope.global(slot, None, <Quad>::__expand_as_type(scope)),
            0usize.into_expand(scope),
            usize::MAX.into_expand(scope),
        )
    };
    let (src, mut dst) = (view(0), view(3));
    copy4::expand(scope, &src, &mut dst);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal copy4"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal copy4 source"))
}

// Sums the d[1] planes of d[0] values that SPLITK tiles wrote to p, in plane order, then adds r.
#[cube(no_debug_symbols)]
fn splitk_sum(p: &[u32], r: &[u32], y: &mut [u32], d: &[u32]) {
    let (len, parts) = (d[0], d[1]);
    let e = CUBE_POS_X * 256 + UNIT_POS;
    if e < len {
        let mut v = f32::reinterpret(p[e as usize]);
        for z in 1..parts {
            v += f32::reinterpret(p[(z * len + e) as usize]);
        }
        y[e as usize] = u32::reinterpret(v + f32::reinterpret(r[e as usize]));
    }
}

pub(super) fn splitk_sum_source() -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(256).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("splitk_sum"),
    );
    let scope = &builder.scope;
    let view = |slot| {
        slice::from_raw_parts::<u32>(
            scope,
            scope.global(slot, None, <u32>::__expand_as_type(scope)),
            0usize.into_expand(scope),
            usize::MAX.into_expand(scope),
        )
    };
    let mut y = view(2);
    splitk_sum::expand(scope, &view(0), &view(1), &mut y, &view(3));
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal split-K sum"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal split-K sum source"))
}
