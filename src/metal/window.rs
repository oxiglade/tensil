use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// Shape words: Q and K/V heads, head dim, window, rows, cached history, cache cursor, whether there are
// sinks, and the FP32 scale.
const QH: usize = 0;
const KH: usize = 1;
const DIM: usize = 2;
const WINDOW: usize = 3;
const ROWS: usize = 4;
const HISTORY: usize = 5;
const CURSOR: usize = 6;
const SINKS: usize = 7;
const SCALE: usize = 8;

// Windows up to this many keys keep every score in threadgroup memory, after which `attention` holds
// 1/z.
pub(super) const SHARED_WINDOW: u32 = 128;

#[cube(no_debug_symbols)]
fn neg_inf() -> f32 {
    f32::reinterpret(0xff800000u32)
}

// Where key `t`'s row for K/V head offset `kv` starts: in the new keys or, before `history`, at ring
// slot `slot` of the cache.
#[cube(no_debug_symbols)]
fn key_at(t: u32, history: u32, slot: u32, stride: usize, kv: usize) -> usize {
    select(t < history, slot as usize, (t - history) as usize) * stride + kv
}

// The query's dot with key `j`, summed across the simdgroup.
#[cube(no_debug_symbols)]
fn logit(q: &[f32], qi: usize, k: &[f32], j: usize, dim: u32, lane: u32) -> f32 {
    let mut dot = 0.0f32;
    let mut d = lane;
    while d < dim {
        dot += q[qi + d as usize] * k[j + d as usize];
        d += 32;
    }
    plane_sum(dot)
}

// The stock `attention` for windows up to SHARED_WINDOW keys: one threadgroup per head and row, four
// simdgroups scoring keys, the first softmaxing them with the head's sink, then each thread one output
// dimension in key order.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn shared(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    cache_k: &[f32],
    cache_v: &[f32],
    sinks: &[f32],
    out: &mut [f32],
    s: &[u32],
) {
    let mut scores = Shared::<[f32]>::new_slice(comptime![(SHARED_WINDOW + 1) as usize]);
    let (head, row) = (CUBE_POS_X, CUBE_POS_Y);
    let tid = UNIT_POS;
    let (sg, lane) = (tid / 32, tid % 32);
    let (window, history, dim) = (s[WINDOW], s[HISTORY], s[DIM]);
    let kv = head / (s[QH] / s[KH]);
    let end = history + row + 1;
    let len = select(end < window, end, window);
    let start = end - len;
    let oldest = (s[CURSOR] + window - history) % window;
    let stride = (s[KH] * dim) as usize;
    let qi = (row * s[QH] + head) as usize * dim as usize;
    let kd = (kv * dim) as usize;
    let mut i = sg;
    while i < len {
        let t = start + i;
        let j = key_at(t, history, (oldest + t) % window, stride, kd);
        let x = if t < history {
            logit(q, qi, cache_k, j, dim, lane)
        } else {
            logit(q, qi, keys, j, dim, lane)
        };
        if lane == 0 {
            scores[i as usize] = x * f32::reinterpret(s[SCALE]);
        }
        i += 4;
    }
    sync_cube();
    if sg == 0 {
        let mut sink = neg_inf();
        if s[SINKS] != 0 {
            sink = sinks[head as usize];
        }
        let mut m = sink;
        let mut i = lane;
        while i < len {
            m = f32::max(m, scores[i as usize]);
            i += 32;
        }
        m = plane_max(m);
        let mut z = 0.0f32;
        if lane == 0 && s[SINKS] != 0 {
            z = f32::exp(sink - m);
        }
        i = lane;
        while i < len {
            let p = f32::exp(scores[i as usize] - m);
            scores[i as usize] = p;
            z += p;
            i += 32;
        }
        z = plane_sum(z);
        if lane == 0 {
            scores[window as usize] = 1.0f32 / z;
        }
    }
    sync_cube();
    let mut d = tid;
    while d < dim {
        let mut sum = 0.0f32;
        let mut i = 0u32;
        while i < len {
            let t = start + i;
            let j = key_at(t, history, (oldest + t) % window, stride, kd) + d as usize;
            let x = if t < history { cache_v[j] } else { values[j] };
            sum += scores[i as usize] * x;
            i += 1;
        }
        out[qi + d as usize] = sum * scores[window as usize];
        d += 128;
    }
}

// The stock `attention_online` for longer windows: 128-key tiles with a running max and sum, each
// threadgroup one 128-wide slice of a head's output dimensions.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn online(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    cache_k: &[f32],
    cache_v: &[f32],
    sinks: &[f32],
    out: &mut [f32],
    s: &[u32],
) {
    let mut scores = Shared::<[f32]>::new_slice(128usize);
    let mut stats = Shared::<[f32]>::new_slice(2usize);
    let (head, row) = (CUBE_POS_X, CUBE_POS_Y);
    let tid = UNIT_POS;
    let (sg, lane) = (tid / 32, tid % 32);
    let (window, history, cursor, dim) = (s[WINDOW], s[HISTORY], s[CURSOR], s[DIM]);
    let kv = head / (s[QH] / s[KH]);
    let d = CUBE_POS_Z * 128 + tid;
    let end = history + row + 1;
    let start = end - select(end < window, end, window);
    let oldest = select(
        cursor >= history,
        cursor - history,
        window - (history - cursor),
    );
    let stride = (s[KH] * dim) as usize;
    let qi = (row * s[QH] + head) as usize * dim as usize;
    let kd = (kv * dim) as usize;
    let mut m = neg_inf();
    if s[SINKS] != 0 {
        m = sinks[head as usize];
    }
    let mut z = select(m.is_nan() || m.is_inf(), 0.0f32, 1.0f32);
    let mut sum = 0.0f32;
    let mut base = start;
    while base < end {
        let left = end - base;
        let len = select(left < 128, left, 128u32);
        let mut i = sg;
        while i < len {
            let t = base + i;
            let slot = select(t >= window - oldest, t - (window - oldest), oldest + t);
            let j = key_at(t, history, slot, stride, kd);
            let x = if t < history {
                logit(q, qi, cache_k, j, dim, lane)
            } else {
                logit(q, qi, keys, j, dim, lane)
            };
            if lane == 0 {
                scores[i as usize] = x * f32::reinterpret(s[SCALE]);
            }
            i += 4;
        }
        sync_cube();
        if sg == 0 {
            let mut next = m;
            let mut i = lane;
            while i < len {
                next = f32::max(next, scores[i as usize]);
                i += 32;
            }
            next = plane_max(next);
            // The sink and all previous keys are already in the old max's exponent frame.
            let factor = f32::exp(m - next);
            let mut mass = 0.0f32;
            i = lane;
            while i < len {
                let p = f32::exp(scores[i as usize] - next);
                scores[i as usize] = p;
                mass += p;
                i += 32;
            }
            z = z * factor + plane_sum(mass);
            m = next;
            if lane == 0 {
                stats[0] = factor;
                stats[1] = z;
            }
        }
        sync_cube();
        if d < dim {
            sum *= stats[0];
            let mut i = 0u32;
            while i < len {
                let t = base + i;
                let slot = select(t >= window - oldest, t - (window - oldest), oldest + t);
                let j = key_at(t, history, slot, stride, kd) + d as usize;
                let x = if t < history { cache_v[j] } else { values[j] };
                sum += scores[i as usize] * x;
                i += 1;
            }
        }
        base += len;
        if base == end {
            if d < dim {
                out[qi + d as usize] = sum / stats[1];
            }
        } else {
            sync_cube();
        }
    }
}

// The stock `commit_kv`: the newest rows of K and V, up to a window of them, into the cache ring.
#[cube(no_debug_symbols)]
fn commit(k: &[f32], v: &[f32], cache_k: &mut [f32], cache_v: &mut [f32], s: &[u32]) {
    let x = CUBE_POS_X * 128 + UNIT_POS;
    let stride = s[KH] * s[DIM];
    if x < stride {
        let (n, window) = (s[ROWS], s[WINDOW]);
        let t = n - select(n < window, n, window) + CUBE_POS_Y;
        let src = t as usize * stride as usize + x as usize;
        let dst = ((s[CURSOR] + t) % window) as usize * stride as usize + x as usize;
        cache_k[dst] = k[src];
        cache_v[dst] = v[src];
    }
}

// Kernel 0 is `attention`, 1 `attention_online` and 2 `commit_kv`. Float contraction stays as Metal
// compiles the stock text.
pub(super) fn source(kernel: u32) -> Result<CString> {
    let name = match kernel {
        0 => "attention",
        1 => "attention_online",
        2 => "commit_kv",
        _ => return Err(Error::Unsupported("Metal window attention kernel")),
    };
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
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
    if kernel == 2 {
        let (k, v, s) = (buffer!(f32, 0), buffer!(f32, 1), buffer!(u32, 4));
        let (mut ck, mut cv) = (buffer!(f32, 2), buffer!(f32, 3));
        commit::expand(scope, &k, &v, &mut ck, &mut cv, &s);
    } else {
        let (q, keys, values) = (buffer!(f32, 0), buffer!(f32, 1), buffer!(f32, 2));
        let (ck, cv, sinks, s) = (
            buffer!(f32, 3),
            buffer!(f32, 4),
            buffer!(f32, 5),
            buffer!(u32, 7),
        );
        let mut out = buffer!(f32, 6);
        if kernel == 0 {
            shared::expand(scope, &q, &keys, &values, &ck, &cv, &sinks, &mut out, &s);
        } else {
            online::expand(scope, &q, &keys, &values, &ck, &cv, &sinks, &mut out, &s);
        }
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal window attention"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal window attention source"))
}
