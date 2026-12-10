use super::gemm::put;
use super::tile::tile_mma;
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// FlashShape words: queries, keys, Q heads, K/V heads, Q and K/V row strides and the FP32 scale.
const QUERIES: usize = 0;
const KEYS: usize = 1;
const Q_HEADS: usize = 2;
const KV_HEADS: usize = 3;
const Q_STRIDE: usize = 4;
const KV_STRIDE: usize = 5;
const SCALE: usize = 6;

// Row pitch of the staged Q, K and V tiles: head dim 128 padded by 4.
const LD: u32 = 132;

#[cube(no_debug_symbols)]
fn neg_inf() -> f32 {
    f32::reinterpret(0xff800000u32)
}

// x rounded to BF16 unless `exact`, kept as FP32; NaN stays as it is.
#[cube(no_debug_symbols)]
fn round(x: f32, #[comptime] exact: bool) -> f32 {
    let mut r = x;
    if comptime![!exact] {
        let u = u32::reinterpret(x);
        r = select(
            x.is_nan(),
            x,
            f32::reinterpret(((u + 0x7fff + ((u >> 16) & 1)) >> 16) << 16),
        );
    }
    r
}

// One head-dim slab's products into `even` or `odd` by the slab's parity.
#[cube(no_debug_symbols)]
fn score_slab(
    even: &mut Array<f32>,
    odd: &mut Array<f32>,
    a: &Array<f32>,
    b: &Array<f32>,
    #[comptime] d: u32,
) {
    if comptime![d.is_multiple_of(2)] {
        tile_mma(even, a, b, 1u32, 2u32);
    } else {
        tile_mma(odd, a, b, 1u32, 2u32);
    }
}

// The stock `flash`: 32 queries of one head per threadgroup by 16 keys per step, after MLX's
// steel_attention. Each simdgroup's 8 rows score K tiles by simdgroup-matrix products with even and odd
// head-dim slabs summed apart, keep an online softmax in exp2, and accumulate P times V. `exact` is
// flash_f32: no BF16 rounding, and NaN in every column whose V is not finite at a key past the
// threadgroup's last tile. `out16` writes BF16.
#[cube(no_debug_symbols)]
fn flash(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    y: &mut [u32],
    s: &[u32],
    #[comptime] exact: bool,
    #[comptime] out16: bool,
) {
    let mut mem = Shared::<[f32]>::new_slice(comptime![(32 * LD) as usize]);
    let mut bad = Shared::<[u32]>::new_slice(128usize);
    let tid = UNIT_POS;
    let (sg, lane) = (tid / 32, tid % 32);
    let (queries, keys) = (s[QUERIES], s[KEYS]);
    let (qs, kvs) = (s[Q_STRIDE], s[KV_STRIDE]);
    let head = CUBE_POS_X;
    let qb = head * 128;
    let kh = (head / (s[Q_HEADS] / s[KV_HEADS])) * 128;
    let q0 = CUBE_POS_Y * 32;
    let offset = keys - queries;
    let mut t = tid;
    while t < 1024 {
        let (r, c) = (t / 32, (t % 32) * 4);
        #[unroll]
        for j in 0..4u32 {
            let mut x = 0.0f32;
            if q0 + r < queries {
                x = q[((q0 + r) * qs + qb + c + j) as usize];
            }
            mem[(r * LD + c + j) as usize] = round(x, exact);
        }
        t += 128;
    }
    if comptime![exact] {
        let mut finite = true;
        let last = offset + q0 + 32;
        let mut t = select(last < keys, last, keys);
        while t < keys {
            let x = v[(t * kvs + kh + tid) as usize];
            finite = finite && !(x.is_nan() || x.is_inf());
            t += 1;
        }
        bad[tid as usize] = select(finite, 0u32, 1u32);
    }
    sync_cube();
    let qid = lane / 4;
    let fm = (qid & 4) + (lane / 2) % 4;
    let fn_ = (qid & 2) * 2 + (lane % 2) * 2;
    let mut qa = Array::<f32>::new(32usize);
    #[unroll]
    for d in 0..16u32 {
        let at = (sg * 8 + fm) * LD + 8 * d + fn_;
        qa[(2 * d) as usize] = mem[at as usize];
        qa[(2 * d + 1) as usize] = mem[(at + 1) as usize];
    }
    sync_cube();
    let row = q0 + sg * 8 + fm;
    let last = row + offset + 1;
    let visible = select(last < keys, last, keys);
    let scale = f32::reinterpret(s[SCALE]) * f32::reinterpret(0x3fb8aa3bu32);
    let mut m = neg_inf();
    let mut l = 0.0f32;
    let mut o = Array::<f32>::new(32usize);
    #[unroll]
    for j in 0..32usize {
        o[j] = 0.0f32;
    }
    let tiles = offset + q0 + 32;
    let end = select(tiles < keys, tiles, keys);
    let mut kb = 0u32;
    while kb < end {
        let mut t = tid;
        while t < 512 {
            let (r, c) = (t / 32, (t % 32) * 4);
            let live = kb + r < keys;
            #[unroll]
            for j in 0..4u32 {
                let mut a = 0.0f32;
                let mut b = 0.0f32;
                if live {
                    a = k[((kb + r) * kvs + kh + c + j) as usize];
                    b = v[((kb + r) * kvs + kh + c + j) as usize];
                }
                mem[(r * LD + c + j) as usize] = round(a, exact);
                mem[(16 * LD + r * LD + c + j) as usize] = round(b, exact);
            }
            t += 128;
        }
        sync_cube();
        // Even head-dim slabs accumulate in `even`, odd in `odd`, each one cell pair per 8-key tile.
        let mut even = Array::<f32>::new(4usize);
        let mut odd = Array::<f32>::new(4usize);
        #[unroll]
        for e in 0..4usize {
            even[e] = 0.0f32;
            odd[e] = 0.0f32;
        }
        #[unroll]
        for d in 0..16u32 {
            let mut a = Array::<f32>::new(2usize);
            let mut b = Array::<f32>::new(4usize);
            a[0] = qa[(2 * d) as usize];
            a[1] = qa[(2 * d + 1) as usize];
            #[unroll]
            for f in 0..2u32 {
                b[(2 * f) as usize] = mem[((8 * f + fn_) * LD + 8 * d + fm) as usize];
                b[(2 * f + 1) as usize] = mem[((8 * f + fn_ + 1) * LD + 8 * d + fm) as usize];
            }
            score_slab(&mut even, &mut odd, &a, &b, d);
        }
        let mut p = Array::<f32>::new(4usize);
        let mut best = neg_inf();
        #[unroll]
        for f in 0..2u32 {
            #[unroll]
            for e in 0..2u32 {
                let i = (2 * f + e) as usize;
                let x = even[i] + odd[i];
                p[i] = select(kb + 8 * f + fn_ + e < visible, x * scale, neg_inf());
                best = f32::max(best, p[i]);
            }
        }
        best = f32::max(best, plane_shuffle_xor(best, 1u32));
        best = f32::max(best, plane_shuffle_xor(best, 8u32));
        let next = f32::max(m, best);
        let alpha = f32::exp2(m - next);
        let mut sum = 0.0f32;
        #[unroll]
        for i in 0..4usize {
            p[i] = f32::exp2(p[i] - next);
            sum += p[i];
        }
        sum += plane_shuffle_xor(sum, 1u32);
        sum += plane_shuffle_xor(sum, 8u32);
        l = l * alpha + sum;
        m = next;
        #[unroll]
        for j in 0..32usize {
            o[j] *= alpha;
        }
        #[unroll]
        for f in 0..2u32 {
            let mut a = Array::<f32>::new(2usize);
            let mut b = Array::<f32>::new(32usize);
            a[0] = p[(2 * f) as usize];
            a[1] = p[(2 * f + 1) as usize];
            #[unroll]
            for j in 0..16u32 {
                let at = 16 * LD + (8 * f + fm) * LD + 8 * j + fn_;
                b[(2 * j) as usize] = mem[at as usize];
                b[(2 * j + 1) as usize] = mem[(at + 1) as usize];
            }
            tile_mma(&mut o, &a, &b, 1u32, 16u32);
        }
        sync_cube();
        kb += 16;
    }
    if row < queries {
        #[unroll]
        for j in 0..16u32 {
            let mut v0 = o[(2 * j) as usize] / l;
            let mut v1 = o[(2 * j + 1) as usize] / l;
            if comptime![exact] {
                let nan = f32::reinterpret(0x7fc00000u32);
                v0 = select(bad[(8 * j + fn_) as usize] != 0, nan, v0);
                v1 = select(bad[(8 * j + fn_ + 1) as usize] != 0, nan, v1);
            }
            put(y, row * qs + qb + 8 * j + fn_, v0, v1, out16);
        }
    }
}

// Mode 0 is flash_f32, 1 flash_bf16 and 2 flash_bf16_out. Their float contraction stays as Metal
// compiles the stock text.
pub(super) fn source(mode: u32) -> Result<CString> {
    let name = match mode {
        0 => "flash_f32",
        1 => "flash_bf16",
        2 => "flash_bf16_out",
        _ => return Err(Error::Unsupported("Metal flash attention mode")),
    };
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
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
    let (q, k, v, s) = (
        buffer!(f32, 0),
        buffer!(f32, 1),
        buffer!(f32, 2),
        buffer!(u32, 4),
    );
    let mut y = buffer!(u32, 3);
    flash::expand(scope, &q, &k, &v, &mut y, &s, mode == 0, mode == 2);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal flash attention"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal flash attention source"))
}
