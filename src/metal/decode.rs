use super::fp::{exp_tail, maximum, multiply};
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// SplitShape words: keys, splits, keys per split, K/V row width, Q heads per K/V head and the FP32 scale.
const KEYS: usize = 0;
const SPLITS: usize = 1;
const CHUNK: usize = 2;
const KV_WIDTH: usize = 3;
const GROUPS: usize = 4;
const SCALE: usize = 5;

#[cube(no_debug_symbols)]
fn weight(d: f32) -> f32 {
    select(d < -80.0f32, exp_tail(d, 1.0f32), f32::exp(d))
}

#[cube(no_debug_symbols)]
fn neg_inf() -> f32 {
    f32::reinterpret(0xff800000u32)
}

// Lane `lane`'s float4 of a 128-wide row at `base` dotted with q's, summed across the simdgroup.
#[cube(no_debug_symbols)]
fn dot4(q: &[f32], qb: u32, k: &[f32], base: u32, lane: u32) -> f32 {
    let (a, b) = (qb + 4 * lane, base + 4 * lane);
    plane_sum(
        (q[a as usize] * k[b as usize] + q[(a + 1) as usize] * k[(b + 1) as usize])
            + (q[(a + 2) as usize] * k[(b + 2) as usize]
                + q[(a + 3) as usize] * k[(b + 3) as usize]),
    )
}

// The largest of the simdgroup's values by `maximum`, in xor-butterfly order.
#[cube(no_debug_symbols)]
fn peak32(x: f32) -> f32 {
    let mut m = x;
    #[unroll]
    for i in 0..5u32 {
        m = maximum(m, plane_shuffle_xor(m, 1u32 << i));
    }
    m
}

// The stock `decode_split_partial`: one split of one head's keys reduced to its unnormalized output,
// peak score and weight sum, 130 floats per split.
#[cube(no_debug_symbols)]
fn partial(q: &[f32], k: &[f32], v: &[f32], part: &mut [f32], s: &[u32]) {
    let mut p = Shared::<[f32]>::new_slice(128usize);
    let mut stats = Shared::<[f32]>::new_slice(2usize);
    let t = UNIT_POS;
    let (sg, lane) = (t / 32, t % 32);
    let (h, split) = (CUBE_POS_X, CUBE_POS_Y);
    let (keys, chunk, kv) = (s[KEYS], s[CHUNK], s[KV_WIDTH]);
    let first = split * chunk;
    let count = select(chunk < keys - first, chunk, keys - first);
    let kh = (h / s[GROUPS]) * 128;
    let qb = h * 128;
    let mut i = sg;
    while i < count {
        let dot = dot4(q, qb, k, (first + i) * kv + kh, lane);
        if lane == 0 {
            p[i as usize] = multiply(dot, f32::reinterpret(s[SCALE]));
        }
        i += 4;
    }
    sync_cube();
    if sg == 0 {
        let mut m = p[select(lane < count, lane, 0u32) as usize];
        let mut i = lane + 32;
        while i < count {
            m = maximum(m, p[i as usize]);
            i += 32;
        }
        m = peak32(m);
        if lane == 0 {
            stats[0] = m;
        }
    }
    sync_cube();
    let m = stats[0];
    // A split whose keys all score -inf gets zero weights, not -inf - -inf.
    if t < count {
        let d = p[t as usize] - m;
        p[t as usize] = select(m == neg_inf(), 0.0f32, weight(d));
    }
    sync_cube();
    if sg == 0 {
        let mut sum = 0.0f32;
        let mut i = lane;
        while i < count {
            sum += p[i as usize];
            i += 32;
        }
        sum = plane_sum(sum);
        if lane == 0 {
            stats[1] = sum;
        }
    }
    sync_cube();
    let mut even = 0.0f32;
    let mut odd = 0.0f32;
    let vb = kh + t;
    let mut i = 0u32;
    while i + 1 < count {
        even += p[i as usize] * v[((first + i) * kv + vb) as usize];
        odd += p[(i + 1) as usize] * v[((first + i + 1) * kv + vb) as usize];
        i += 2;
    }
    if i < count {
        even += p[i as usize] * v[((first + i) * kv + vb) as usize];
    }
    let out = (h * s[SPLITS] + split) * 130;
    part[(out + t) as usize] = even + odd;
    if t == 0 {
        part[(out + 128) as usize] = m;
        part[(out + 129) as usize] = stats[1];
    }
}

// The stock `decode_split_combine`: each head's splits merged in split order.
#[cube(no_debug_symbols)]
fn combine(y: &mut [f32], part: &[f32], s: &[u32]) {
    let (h, t) = (CUBE_POS_X, UNIT_POS);
    let splits = s[SPLITS];
    let b = h * splits * 130;
    let mut peak = part[(b + 128) as usize];
    let mut j = 1u32;
    while j < splits {
        peak = maximum(peak, part[(b + j * 130 + 128) as usize]);
        j += 1;
    }
    let mut total = 0.0f32;
    let mut acc = 0.0f32;
    j = 0;
    while j < splits {
        let at = b + j * 130;
        let m = part[(at + 128) as usize];
        let w = select(m == neg_inf(), 0.0f32, weight(m - peak));
        total += w * part[(at + 129) as usize];
        acc += w * part[(at + t) as usize];
        j += 1;
    }
    y[(h * 128 + t) as usize] = acc / total;
}

// The stock `decode_vector`: one pass per head, simdgroup sg taking keys sg, sg+32, ... in blocks of up to
// 32 keys with one score per lane, then the 32 simdgroups merged once.
#[cube(no_debug_symbols)]
#[allow(clippy::manual_div_ceil)]
fn vector(q: &[f32], k: &[f32], v: &[f32], y: &mut [f32], s: &[u32]) {
    let mut peaks = Shared::<[f32]>::new_slice(32usize);
    let mut sums = Shared::<[f32]>::new_slice(32usize);
    let mut weights = Shared::<[f32]>::new_slice(32usize);
    let mut denominator = Shared::<[f32]>::new_slice(1usize);
    let mut outs = Shared::<[f32]>::new_slice(4096usize);
    let t = UNIT_POS;
    let (sg, lane) = (t / 32, t % 32);
    let h = CUBE_POS_X;
    let (keys, kv) = (s[KEYS], s[KV_WIDTH]);
    let scale = f32::reinterpret(s[SCALE]);
    let kh = (h / s[GROUPS]) * 128;
    let qb = h * 128;
    let mut m = neg_inf();
    let mut sum = 0.0f32;
    let mut acc = Array::<f32>::new(4usize);
    #[unroll]
    for e in 0..4usize {
        acc[e] = 0.0f32;
    }
    let mut base = sg;
    while base < keys {
        let left = (keys - base + 31) / 32;
        let n = select(left < 32, left, 32u32);
        let mut score = neg_inf();
        let mut j = 0u32;
        while j < n {
            let dot = multiply(dot4(q, qb, k, (base + 32 * j) * kv + kh, lane), scale);
            if lane == j {
                score = dot;
            }
            j += 1;
        }
        let peak = maximum(m, peak32(score));
        let d = score - peak;
        let e = m - peak;
        // Until a score is finite or NaN, -inf keys add nothing: weight 0, rescale 1.
        let none = peak == neg_inf();
        let w = select(lane < n && !none, weight(d), 0.0f32);
        let old = select(none, 1.0f32, weight(e));
        sum = sum * old + plane_sum(w);
        #[unroll]
        for c in 0..4usize {
            acc[c] *= old;
        }
        j = 0;
        while j < n {
            let wj = plane_shuffle(w, j);
            let at = (base + 32 * j) * kv + kh + 4 * lane;
            #[unroll]
            for c in 0..4u32 {
                acc[c as usize] += wj * v[(at + c) as usize];
            }
            j += 1;
        }
        m = peak;
        base += 1024;
    }
    if lane == 0 {
        peaks[sg as usize] = m;
        sums[sg as usize] = sum;
    }
    #[unroll]
    for c in 0..4u32 {
        outs[((sg * 32 + lane) * 4 + c) as usize] = acc[c as usize];
    }
    sync_cube();
    if sg == 0 {
        let mine = peaks[lane as usize];
        let peak = peak32(mine);
        let w = select(mine == neg_inf(), 0.0f32, weight(mine - peak));
        weights[lane as usize] = w;
        let total = plane_sum(w * sums[lane as usize]);
        if lane == 0 {
            denominator[0] = total;
        }
    }
    sync_cube();
    if t < 128 {
        let mut out = 0.0f32;
        for g in 0..32u32 {
            out += weights[g as usize] * outs[(g * 128 + t) as usize];
        }
        y[(h * 128 + t) as usize] = out / denominator[0];
    }
}

// The split-decode kernels by index: decode_split_partial, decode_split_combine, decode_vector.
pub(super) fn split_source(kernel: u32) -> Result<CString> {
    let (name, threads) = match kernel {
        0 => ("decode_split_partial", 128),
        1 => ("decode_split_combine", 128),
        2 => ("decode_vector", 1024),
        _ => return Err(Error::Unsupported("Metal split decode kernel")),
    };
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(threads).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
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
    match kernel {
        0 => {
            let (q, k, v, s) = (
                buffer!(f32, 0),
                buffer!(f32, 1),
                buffer!(f32, 2),
                buffer!(u32, 4),
            );
            let mut part = buffer!(f32, 3);
            partial::expand(scope, &q, &k, &v, &mut part, &s);
        }
        1 => {
            let (part, s) = (buffer!(f32, 3), buffer!(u32, 4));
            let mut y = buffer!(f32, 0);
            combine::expand(scope, &mut y, &part, &s);
        }
        _ => {
            let (q, k, v, s) = (
                buffer!(f32, 0),
                buffer!(f32, 1),
                buffer!(f32, 2),
                buffer!(u32, 4),
            );
            let mut y = buffer!(f32, 5);
            vector::expand(scope, &q, &k, &v, &mut y, &s);
        }
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal split decode"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal split decode source"))
}
