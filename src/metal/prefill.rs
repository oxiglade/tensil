use super::tile::tile_mma;
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// PrefillShape words: Q, K, V and Y row and head strides, then queries, keys, Q heads, K/V heads, the
// causal offset and the FP32 scale.
const Q_ROW: usize = 0;
const Q_HEAD: usize = 1;
const K_ROW: usize = 2;
const K_HEAD: usize = 3;
const V_ROW: usize = 4;
const V_HEAD: usize = 5;
const Y_ROW: usize = 6;
const Y_HEAD: usize = 7;
const KEYS: usize = 9;
const Q_HEADS: usize = 10;
const KV_HEADS: usize = 11;
const OFFSET: usize = 12;
const SCALE: usize = 13;

// Keys each variant's score rows hold, up to the 513 (padded to 520) the FP32 schedule fuses. Metal sizes
// stock prefill8's scores at dispatch; CubeCL declares threadgroup memory at a fixed size, so each run
// takes the smallest variant that fits.
pub(super) const CAPACITIES: [u32; 3] = [128, 256, 520];

#[cube(no_debug_symbols)]
fn umin(a: u32, b: u32) -> u32 {
    select(a < b, a, b)
}

#[cube(no_debug_symbols)]
fn finite(x: f32) -> bool {
    !(x.is_nan() || x.is_inf())
}

// One 8x8 MMA into the lane's two cells of `acc`.
#[cube(no_debug_symbols)]
fn mma8(acc: &mut Array<f32>, a0: f32, a1: f32, b0: f32, b1: f32) {
    let mut a = Array::<f32>::new(2usize);
    let mut b = Array::<f32>::new(2usize);
    a[0] = a0;
    a[1] = a1;
    b[0] = b0;
    b[1] = b1;
    tile_mma(acc, &a, &b, 1u32, 1u32);
}

// The stock `prefill8`: 8 query rows of one head per threadgroup. Scores go to threadgroup memory by
// simdgroup-matrix tiles (the head's two 64-wide halves summed apart) with a per-key tail, each row is
// softmaxed in place, P times V runs over the key tiles every row sees, and each output then adds its
// remaining visible keys and turns NaN when a later masked value is not finite. `scan4` scans V four
// keys at a time and `reg` keeps Q and P tiles in registers; neither changes a result.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn prefill8(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    y: &mut [f32],
    s: &[u32],
    #[comptime] cap: u32,
    #[comptime] scan4: bool,
    #[comptime] reg: bool,
) {
    let (keys, offset) = (s[KEYS], s[OFFSET]);
    let scale = f32::reinterpret(s[SCALE]);
    let (qr, kr, vr, yr) = (s[Q_ROW], s[K_ROW], s[V_ROW], s[Y_ROW]);
    let tid = UNIT_POS;
    let (sg, lane) = (tid / 32, tid % 32);
    let qid = lane / 4;
    let sm = (qid & 4) + (lane / 2) % 4;
    let sn = (qid & 2) * 2 + (lane % 2) * 2;
    let mut p = Shared::<[f32]>::new_slice(comptime![(8 * cap) as usize]);
    let row = CUBE_POS_Y * 8;
    let end = umin(keys, offset + row + 8);
    let end8 = end & 0xfffffff8u32;
    let pitch = (keys + 7) & 0xfffffff8u32;
    let gx = CUBE_POS_X;
    let kh = gx / (s[Q_HEADS] / s[KV_HEADS]);
    let qb = gx * s[Q_HEAD] + (row + sm) * qr + sn;
    let (kb, vb, yb) = (kh * s[K_HEAD], kh * s[V_HEAD], gx * s[Y_HEAD]);
    let mut qa = Array::<f32>::new(32usize);
    if comptime![reg] {
        #[unroll]
        for d in 0..16u32 {
            qa[(2 * d) as usize] = q[(qb + 8 * d) as usize];
            qa[(2 * d + 1) as usize] = q[(qb + 8 * d + 1) as usize];
        }
    }
    let mut t = sg * 8;
    while t < end8 {
        let mut c = Array::<f32>::new(2usize);
        let mut c1 = Array::<f32>::new(2usize);
        #[unroll]
        for e in 0..2usize {
            c[e] = f32::reinterpret(0u32);
            c1[e] = f32::reinterpret(0u32);
        }
        let bt = kb + (t + sn) * kr + sm;
        #[unroll]
        for d in 0..8u32 {
            let (mut a0, mut a1) = (q[(qb + 8 * d) as usize], q[(qb + 8 * d + 1) as usize]);
            if comptime![reg] {
                a0 = qa[(2 * d) as usize];
                a1 = qa[(2 * d + 1) as usize];
            }
            let b = bt + 8 * d;
            mma8(&mut c, a0, a1, k[b as usize], k[(b + kr) as usize]);
        }
        #[unroll]
        for d in 8..16u32 {
            let (mut a0, mut a1) = (q[(qb + 8 * d) as usize], q[(qb + 8 * d + 1) as usize]);
            if comptime![reg] {
                a0 = qa[(2 * d) as usize];
                a1 = qa[(2 * d + 1) as usize];
            }
            let b = bt + 8 * d;
            mma8(&mut c1, a0, a1, k[b as usize], k[(b + kr) as usize]);
        }
        c[0] += c1[0];
        c[1] += c1[1];
        p[(sm * pitch + t + sn) as usize] = c[0];
        p[(sm * pitch + t + sn + 1) as usize] = c[1];
        t += 32;
    }
    #[unroll]
    for h in 0..2u32 {
        let r = sg + 4 * h;
        let mut t = end8;
        while t < end {
            let mut dot = f32::reinterpret(0u32);
            #[unroll]
            for e in 0..4u32 {
                let d = lane + 32 * e;
                dot += q[(gx * s[Q_HEAD] + (row + r) * qr + d) as usize]
                    * k[(kb + t * kr + d) as usize];
            }
            dot = plane_sum(dot);
            if lane == 0 {
                p[(r * pitch + t) as usize] = dot;
            }
            t += 1;
        }
    }
    sync_cube();
    #[unroll]
    for h in 0..2u32 {
        let r = sg + 4 * h;
        let visible = umin(keys, offset + row + r + 1);
        let base = r * pitch;
        let mut m = f32::reinterpret(0xff800000u32);
        let mut i = lane;
        while i < visible {
            m = f32::max(m, p[(base + i) as usize] * scale);
            i += 32;
        }
        m = plane_max(m);
        let mut z = f32::reinterpret(0u32);
        i = lane;
        while i < visible {
            let e = f32::exp(p[(base + i) as usize] * scale - m);
            p[(base + i) as usize] = e;
            z += e;
            i += 32;
        }
        z = plane_sum(z);
        i = lane;
        while i < visible {
            p[(base + i) as usize] /= z;
            i += 32;
        }
    }
    sync_cube();
    // Only V tiles visible to all eight rows: zero times a masked NaN is still NaN.
    let common = umin(keys, offset + row + 1) & 0xfffffff8u32;
    let out = yb + (row + sm) * yr + sg * 8 + sn;
    if comptime![reg] {
        let mut c = Array::<f32>::new(8usize);
        #[unroll]
        for e in 0..8usize {
            c[e] = f32::reinterpret(0u32);
        }
        let mut t = 0u32;
        while t < common {
            let mut a = Array::<f32>::new(2usize);
            let mut b = Array::<f32>::new(8usize);
            a[0] = p[(sm * pitch + t + sn) as usize];
            a[1] = p[(sm * pitch + t + sn + 1) as usize];
            #[unroll]
            for j in 0..4u32 {
                let at = vb + (t + sm) * vr + sg * 8 + 32 * j + sn;
                b[(2 * j) as usize] = v[at as usize];
                b[(2 * j + 1) as usize] = v[(at + 1) as usize];
            }
            tile_mma(&mut c, &a, &b, 1u32, 4u32);
            t += 8;
        }
        #[unroll]
        for j in 0..4u32 {
            y[(out + 32 * j) as usize] = c[(2 * j) as usize];
            y[(out + 32 * j + 1) as usize] = c[(2 * j + 1) as usize];
        }
    } else {
        #[unroll]
        for j in 0..4u32 {
            let mut c = Array::<f32>::new(2usize);
            c[0] = f32::reinterpret(0u32);
            c[1] = f32::reinterpret(0u32);
            let mut t = 0u32;
            while t < common {
                let at = vb + (t + sm) * vr + sg * 8 + 32 * j + sn;
                mma8(
                    &mut c,
                    p[(sm * pitch + t + sn) as usize],
                    p[(sm * pitch + t + sn + 1) as usize],
                    v[at as usize],
                    v[(at + 1) as usize],
                );
                t += 8;
            }
            y[(out + 32 * j) as usize] = c[0];
            y[(out + 32 * j + 1) as usize] = c[1];
        }
    }
    sync_storage();
    let d = sg * 32 + lane;
    let lower = umin(keys, offset + row + 1);
    let mut latest = 0u32;
    let mut t = keys;
    if comptime![scan4] {
        while latest == 0 && t - lower >= 4 {
            let at = vb + (t - 4) * vr + d;
            let (x0, x1) = (v[(at + 3 * vr) as usize], v[(at + 2 * vr) as usize]);
            let (x2, x3) = (v[(at + vr) as usize], v[at as usize]);
            if !(finite(x0) && finite(x1) && finite(x2) && finite(x3)) {
                latest = select(
                    !finite(x0),
                    t,
                    select(!finite(x1), t - 1, select(!finite(x2), t - 2, t - 3)),
                );
            } else {
                t -= 4;
            }
        }
    }
    while latest == 0 && t > lower {
        if !finite(v[(vb + (t - 1) * vr + d) as usize]) {
            latest = t;
        }
        t -= 1;
    }
    #[unroll]
    for r in 0..8u32 {
        let visible = umin(keys, offset + row + r + 1);
        let index = yb + (row + r) * yr + d;
        let mut acc = y[index as usize];
        let mut t = common;
        while t < visible {
            acc += p[(r * pitch + t) as usize] * v[(vb + t * vr + d) as usize];
            t += 1;
        }
        y[index as usize] = select(latest > visible, f32::reinterpret(0x7fc00000u32), acc);
    }
}

// prefill8 holding `cap` keys of scores per row, with stock's V scan and register variants. Its float
// contraction stays as Metal compiles the stock text.
pub(super) fn source(cap: u32, scan4: bool, reg: bool) -> Result<CString> {
    if !CAPACITIES.contains(&cap) {
        return Err(Error::Unsupported("Metal prefill attention capacity"));
    }
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_debug_info()
        .kernel_name("prefill8"),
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
    let mut y = buffer!(f32, 3);
    prefill8::expand(scope, &q, &k, &v, &mut y, &s, cap, scan4, reg);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal prefill attention"))?;
    CString::new(kernel.source)
        .map_err(|_| Error::Invalid("invalid Metal prefill attention source"))
}
