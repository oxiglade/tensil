use super::fp::{add, exp_tail, maximum, multiply, order_key};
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

// PrefillShape words the unsplit decode reads: the K/V row width, keys, Q and K/V heads and the FP32 scale.
const ROW: usize = 4;
const ROW_KEYS: usize = 9;
const Q_HEADS: usize = 10;
const KV_HEADS: usize = 11;
const ROW_SCALE: usize = 13;

#[cube(no_debug_symbols)]
fn finite(x: f32) -> bool {
    !(x.is_nan() || x.is_inf())
}

// Of two float words the NaN, else the larger by `order_key`.
#[cube(no_debug_symbols)]
fn peak_pair(a: u32, b: u32) -> u32 {
    select(
        (a & 0x7fffffff) > 0x7f800000,
        a,
        select(
            (b & 0x7fffffff) > 0x7f800000,
            b,
            select(
                order_key(f32::reinterpret(a)) > order_key(f32::reinterpret(b)),
                a,
                b,
            ),
        ),
    )
}

// The stock `decode_attention` for one head and up to 513 keys: scores to threadgroup memory, one
// thread's sequential peak and sum, then each output's even and odd keys summed apart. Mode 1 takes a
// 513-key peak by `peak_pair` over 32 lane ranges and an xor butterfly. Mode 2 is
// `decode_attention_partitioned`: at 513 keys 256 threads softmax eight 65-key partitions and merge
// them, falling back to the one-pass schedule when a partition saw a non-finite score or value.
#[cube(no_debug_symbols)]
fn attention(q: &[f32], k: &[f32], v: &[f32], y: &mut [f32], s: &[u32], #[comptime] mode: u32) {
    let mut p = Shared::<[f32]>::new_slice(comptime![if mode == 2 { 1568usize } else { 520usize }]);
    let mut stats = Shared::<[f32]>::new_slice(2usize);
    let t = UNIT_POS;
    let (sg, lane) = (t / 32, t % 32);
    let h = CUBE_POS_X;
    let (keys, kv) = (s[ROW_KEYS], s[ROW]);
    let scale = f32::reinterpret(s[ROW_SCALE]);
    let kh = (h / (s[Q_HEADS] / s[KV_HEADS])) * 128;
    let qb = h * 128;
    let mut threads = 128u32;
    let mut done = false;
    if comptime![mode == 2] {
        threads = select(keys == 513, 256u32, 128u32);
        if keys == 513 {
            let first = sg * 65;
            let last = select(first + 65 < keys, first + 65, keys);
            let local = 520 + 131 * sg;
            let mut i = first + lane;
            while i < last {
                let mut even = 0.0f32;
                let mut odd = 0.0f32;
                let mut j = 0u32;
                while j < 128 {
                    even += q[(qb + j) as usize] * k[(i * kv + kh + j) as usize];
                    odd += q[(qb + j + 1) as usize] * k[(i * kv + kh + j + 1) as usize];
                    j += 2;
                }
                p[i as usize] = multiply(even + odd, scale);
                i += 32;
            }
            sync_cube();
            if lane == 0 {
                let mut peak = p[first as usize];
                let mut bad = false;
                let mut i = first;
                while i < last {
                    bad = bad || !finite(p[i as usize]);
                    peak = maximum(peak, p[i as usize]);
                    i += 1;
                }
                p[(local + 128) as usize] = peak;
                p[(local + 130) as usize] = select(bad, 1.0f32, 0.0f32);
            }
            sync_cube();
            i = first + lane;
            while i < last {
                p[i as usize] = weight(p[i as usize] - p[(local + 128) as usize]);
                i += 32;
            }
            sync_cube();
            if lane == 0 {
                let mut sum = 0.0f32;
                let mut i = first;
                while i < last {
                    sum = add(sum, p[i as usize]);
                    i += 1;
                }
                p[(local + 129) as usize] = sum;
            }
            sync_cube();
            i = first + lane;
            while i < last {
                p[i as usize] /= p[(local + 129) as usize];
                i += 32;
            }
            sync_cube();
            let mut value = Array::<f32>::new(4usize);
            #[unroll]
            for c in 0..4usize {
                value[c] = 0.0f32;
            }
            let mut bad = false;
            i = first;
            while i < last {
                let at = i * kv + kh + 4 * lane;
                #[unroll]
                for c in 0..4u32 {
                    let x = v[(at + c) as usize];
                    bad = bad || !finite(x);
                    value[c as usize] += p[i as usize] * x;
                }
                i += 1;
            }
            #[unroll]
            for c in 0..4usize {
                bad = bad || !finite(value[c]);
            }
            bad = plane_any(bad);
            #[unroll]
            for c in 0..4u32 {
                p[(local + 4 * lane + c) as usize] = value[c as usize];
            }
            if lane == 0 {
                p[(local + 130) as usize] =
                    select(bad || p[(local + 130) as usize] != 0.0f32, 1.0f32, 0.0f32);
            }
            sync_cube();
            // Every thread reads the same flags, so all take the same path to the next barrier.
            let mut ok = true;
            for g in 0..8u32 {
                if p[(520 + 131 * g + 130) as usize] != 0.0f32 {
                    ok = false;
                }
            }
            if ok {
                if t < 8 {
                    let mut peak = p[(520 + 128) as usize];
                    for g in 1..8u32 {
                        peak = maximum(peak, p[(520 + 131 * g + 128) as usize]);
                    }
                    let x = p[(520 + 131 * t + 128) as usize] - peak;
                    p[t as usize] = weight(x) * p[(520 + 131 * t + 129) as usize];
                }
                sync_cube();
                if t < 128 {
                    let mut sum = 0.0f32;
                    let mut out = 0.0f32;
                    for g in 0..8u32 {
                        sum += p[g as usize];
                    }
                    for g in 0..8u32 {
                        out += (p[g as usize] / sum) * p[(520 + 131 * g + t) as usize];
                    }
                    y[(qb + t) as usize] = out;
                }
                done = true;
            }
        }
    }
    if !done {
        let mut i = t;
        while i < keys {
            let mut even = 0.0f32;
            let mut odd = 0.0f32;
            let mut j = 0u32;
            while j < 128 {
                even += q[(qb + j) as usize] * k[(i * kv + kh + j) as usize];
                odd += q[(qb + j + 1) as usize] * k[(i * kv + kh + j + 1) as usize];
                j += 2;
            }
            p[i as usize] = multiply(even + odd, scale);
            i += threads;
        }
        sync_cube();
        let mut ordered = false;
        if comptime![mode == 1] {
            ordered = keys == 513;
        }
        if ordered {
            if sg == 0 {
                let first = 513 * lane / 32;
                let end = 513 * (lane + 1) / 32;
                let mut word = u32::reinterpret(p[first as usize]);
                let mut i = first + 1;
                while i < end {
                    word = peak_pair(word, u32::reinterpret(p[i as usize]));
                    i += 1;
                }
                #[unroll]
                for e in 0..5u32 {
                    let step = 1u32 << e;
                    let sibling = plane_shuffle_xor(word, step);
                    if (lane & (2 * step - 1)) == 0 {
                        word = peak_pair(word, sibling);
                    }
                }
                if lane == 0 {
                    stats[0] = f32::reinterpret(word);
                }
            }
        } else if t == 0 {
            let mut a = p[0];
            let mut i = 1u32;
            while i < keys {
                a = maximum(a, p[i as usize]);
                i += 1;
            }
            stats[0] = a;
        }
        sync_cube();
        i = t;
        while i < keys {
            p[i as usize] = weight(p[i as usize] - stats[0]);
            i += threads;
        }
        sync_cube();
        if t == 0 {
            let mut a = 0.0f32;
            let mut i = 0u32;
            while i < keys {
                a = add(a, p[i as usize]);
                i += 1;
            }
            stats[1] = a;
        }
        sync_cube();
        i = t;
        while i < keys {
            p[i as usize] /= stats[1];
            i += threads;
        }
        sync_cube();
        if t < 128 {
            let mut even = 0.0f32;
            let mut odd = 0.0f32;
            let mut i = 0u32;
            while i + 1 < keys {
                even += p[i as usize] * v[(i * kv + kh + t) as usize];
                odd += p[(i + 1) as usize] * v[((i + 1) * kv + kh + t) as usize];
                i += 2;
            }
            if (keys & 1) == 1 {
                even += p[(keys - 1) as usize] * v[((keys - 1) * kv + kh + t) as usize];
            }
            y[(qb + t) as usize] = even + odd;
        }
    }
}

// The unsplit decode attention: mode 0 `decode_attention`, 1 its ordered 513-key peak, 2
// `decode_attention_partitioned`.
pub(super) fn source(mode: u32) -> Result<CString> {
    if mode > 2 {
        return Err(Error::Unsupported("Metal decode attention mode"));
    }
    let name = if mode == 2 {
        "decode_attention_partitioned"
    } else {
        "decode_attention"
    };
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(if mode == 2 { 256 } else { 128 }).into(),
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
    let (q, k, v, s) = (
        buffer!(f32, 0),
        buffer!(f32, 1),
        buffer!(f32, 2),
        buffer!(u32, 4),
    );
    let mut y = buffer!(f32, 3);
    attention::expand(scope, &q, &k, &v, &mut y, &s, mode);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal decode attention"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal decode attention source"))
}

// The split-decode kernels by index: decode_split_partial, decode_split_combine, decode_vector.
#[cfg(tensil_cubecl)]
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
