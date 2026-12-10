use super::mx::Quad;
use super::tile::{put4, tile_mma};
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

const D: u32 = 128;
const BQ: u32 = 32;
const BK: u32 = 16;
// Pitch of the staged K and V rows, padded against bank conflicts.
const LD: u32 = D + 4;

// A value of the row this lane holds, combined over the four lanes that share it, in a fixed order.
#[cube(no_debug_symbols)]
fn row_max(x: f32) -> f32 {
    let y = x.max(plane_shuffle_xor(x, 1u32));
    y.max(plane_shuffle_xor(y, 8u32))
}

#[cube(no_debug_symbols)]
fn row_sum(x: f32) -> f32 {
    let y = x + plane_shuffle_xor(x, 1u32);
    y + plane_shuffle_xor(y, 8u32)
}

// Causal FP32 prefill attention for 128-wide heads: one threadgroup per head and 32-query block, each of
// its four simdgroups owning 8 query rows. Keys and values arrive 16 at a time through threadgroup
// memory; S = Q·Kᵀ and O += P·V run as 8x8 simdgroup matrices, each lane holding cells (sm, sn) and
// (sm, sn + 1) of every fragment, so P feeds P·V from S's registers. Each row keeps a running max and
// sum, rescaled once per key block; keys past a row score -inf. As flash_f32, a column whose V holds a
// non-finite value at a key past a row's last visible one is NaN: inside the block's tiles a zero
// weight times it does that, and `bad`, a mask of each 4 columns per quarter of the threadgroup,
// covers the keys past the last tile. K and V are read as float4. Rows are not bounds-checked, so
// queries must be a multiple of 32, as encodeAttnF32 requires. s holds queries, keys, query heads, key
// heads, the causal offset (keys - queries) and the scale's bits.
#[cube(no_debug_symbols)]
fn attn(q: &[f32], kq: &[Quad], vq: &[Quad], y: &mut [f32], s: &[u32]) {
    let (keys, q_heads, kv_heads, offset) = (s[1], s[2], s[3], s[4]);
    let scale = f32::reinterpret(s[5]);
    let h = CUBE_POS_X;
    let tid = UNIT_POS;
    let lane = tid % 32;
    let qid = lane / 4;
    let sm = (qid & 4) + (lane / 2) % 4;
    let sn = (qid & 2) * 2 + (lane % 2) * 2;
    let kh = h / (q_heads / kv_heads);
    let (qw, kw) = (q_heads * D, kv_heads * D);
    let block0 = CUBE_POS_Y * BQ;
    let row = block0 + (tid / 32) * 8 + sm;
    let end = (offset + block0 + BQ).min(keys);
    let mut bad = Shared::<[u32]>::new_slice(D as usize);
    let mut flags = 0u32;
    let mut t = end + tid / 32;
    while t < keys {
        let x4 = vq[((t * kw + kh * D) / 4 + tid % 32) as usize];
        #[unroll]
        for e in 0..4u32 {
            if (u32::reinterpret(x4.extract(e as usize)) & 0x7f800000) == 0x7f800000 {
                flags |= 1u32 << e;
            }
        }
        t += 4;
    }
    bad[tid as usize] = flags;
    let mut qa = Array::<f32>::new(32usize);
    let mut o = Array::<f32>::new(32usize);
    #[unroll]
    for f in 0..16u32 {
        let at = row * qw + h * D + 8 * f + sn;
        qa[(2 * f) as usize] = q[at as usize];
        qa[(2 * f + 1) as usize] = q[(at + 1) as usize];
        o[(2 * f) as usize] = f32::reinterpret(0u32);
        o[(2 * f + 1) as usize] = f32::reinterpret(0u32);
    }
    // The least finite float, so a row's first key replaces it without an infinity.
    let mut m = f32::reinterpret(0xff7fffffu32);
    let mut l = f32::reinterpret(0u32);
    let mut kv = Shared::<[f32]>::new_slice(comptime![(2 * BK * LD) as usize]);
    let mut kb = 0u32;
    while kb < end {
        sync_cube();
        #[unroll]
        for p in 0..comptime![BK * D / 512] {
            let i = p * 128 + tid;
            let (t, d4) = (i / 32, i % 32);
            let mut kx = Quad::new(0.0f32);
            let mut vx = Quad::new(0.0f32);
            if kb + t < keys {
                let at = ((kb + t) * kw + kh * D) / 4 + d4;
                kx = kq[at as usize];
                vx = vq[at as usize];
            }
            put4(&mut kv, t * LD + 4 * d4, kx);
            put4(&mut kv, BK * LD + t * LD + 4 * d4, vx);
        }
        sync_cube();
        let mut sc = Array::<f32>::new(4usize);
        #[unroll]
        for e in 0..4usize {
            sc[e] = f32::reinterpret(0u32);
        }
        #[unroll]
        for f in 0..16u32 {
            let mut a = Array::<f32>::new(2usize);
            let mut b = Array::<f32>::new(4usize);
            a[0] = qa[(2 * f) as usize];
            a[1] = qa[(2 * f + 1) as usize];
            #[unroll]
            for j in 0..2u32 {
                let at = (8 * j + sn) * LD + 8 * f + sm;
                b[(2 * j) as usize] = kv[at as usize];
                b[(2 * j + 1) as usize] = kv[(at + LD) as usize];
            }
            tile_mma(&mut sc, &a, &b, 1u32, 2u32);
        }
        let mut peak = m;
        #[unroll]
        for e in 0..4u32 {
            let t = kb + 8 * (e / 2) + sn + e % 2;
            let x = select(
                t <= offset + row,
                sc[e as usize] * scale,
                f32::reinterpret(0xff800000u32),
            );
            sc[e as usize] = x;
            peak = peak.max(x);
        }
        peak = row_max(peak);
        let keep = f32::exp(m - peak);
        let mut sum = 0.0f32;
        #[unroll]
        for e in 0..4usize {
            let p = f32::exp(sc[e] - peak);
            sc[e] = p;
            sum += p;
        }
        l = l * keep + row_sum(sum);
        m = peak;
        #[unroll]
        for e in 0..32usize {
            o[e] *= keep;
        }
        #[unroll]
        for j in 0..2u32 {
            let mut a = Array::<f32>::new(2usize);
            let mut b = Array::<f32>::new(32usize);
            a[0] = sc[(2 * j) as usize];
            a[1] = sc[(2 * j + 1) as usize];
            #[unroll]
            for f in 0..16u32 {
                let at = BK * LD + (8 * j + sm) * LD + 8 * f + sn;
                b[(2 * f) as usize] = kv[at as usize];
                b[(2 * f + 1) as usize] = kv[(at + 1) as usize];
            }
            tile_mma(&mut o, &a, &b, 1u32, 16u32);
        }
        kb += BK;
    }
    sync_cube();
    #[unroll]
    for f in 0..16u32 {
        let at = row * qw + h * D + 8 * f + sn;
        let nan = f32::reinterpret(0x7fc00000u32);
        let d = 8 * f + sn;
        let q4 = d / 4;
        let m = (bad[q4 as usize]
            | bad[(32 + q4) as usize]
            | bad[(64 + q4) as usize]
            | bad[(96 + q4) as usize])
            >> (d % 4);
        y[at as usize] = select((m & 1) != 0, nan, o[(2 * f) as usize] / l);
        y[(at + 1) as usize] = select((m & 2) != 0, nan, o[(2 * f + 1) as usize] / l);
    }
}

pub(super) fn source() -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("attn_f32"),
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
    let (q, kq, vq) = (buffer!(f32, 0), buffer!(Quad, 1), buffer!(Quad, 2));
    let mut y = buffer!(f32, 3);
    let s = buffer!(u32, 4);
    attn::expand(scope, &q, &kq, &vq, &mut y, &s);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal FP32 attention"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal FP32 attention source"))
}
