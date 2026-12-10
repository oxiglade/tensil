use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

const D: u32 = 128;
const BQ: u32 = 32;

// Causal FP32 prefill attention for 128-wide heads: one threadgroup per head and 32-query block, each of
// its four simdgroups owning 8 query rows, with lane l holding dims 4l..4l+3. Keys past the block's last
// row are never read. Each row keeps a running max and sum, rescaled as each key arrives. s holds
// queries, keys, query heads, key heads, the causal offset (keys - queries) and the scale's bits.
#[cube(no_debug_symbols)]
fn attn(q: &[f32], k: &[f32], v: &[f32], y: &mut [f32], s: &[u32]) {
    let (keys, q_heads, kv_heads, offset) = (s[1], s[2], s[3], s[4]);
    let scale = f32::reinterpret(s[5]);
    let h = CUBE_POS_X;
    let (sg, lane) = (UNIT_POS / 32, UNIT_POS % 32);
    let kh = h / (q_heads / kv_heads);
    let (qw, kw) = (q_heads * D, kv_heads * D);
    let row0 = CUBE_POS_Y * BQ + sg * 8;
    let mut qa = Array::<f32>::new(32usize);
    let mut o = Array::<f32>::new(32usize);
    let mut m = Array::<f32>::new(8usize);
    let mut l = Array::<f32>::new(8usize);
    #[unroll]
    for r in 0..8u32 {
        #[unroll]
        for e in 0..4u32 {
            qa[(r * 4 + e) as usize] = q[((row0 + r) * qw + h * D + lane * 4 + e) as usize];
            o[(r * 4 + e) as usize] = f32::reinterpret(0u32);
        }
        // The least finite float, so a row's first key replaces it without an infinity.
        m[r as usize] = f32::reinterpret(0xff7fffffu32);
        l[r as usize] = f32::reinterpret(0u32);
    }
    let end = (offset + row0 + 8).min(keys);
    let mut t = 0u32;
    while t < end {
        let mut kv = Array::<f32>::new(8usize);
        #[unroll]
        for e in 0..4u32 {
            kv[e as usize] = k[(t * kw + kh * D + lane * 4 + e) as usize];
            kv[(4 + e) as usize] = v[(t * kw + kh * D + lane * 4 + e) as usize];
        }
        #[unroll]
        for r in 0..8u32 {
            if t <= offset + row0 + r {
                let i = (r * 4) as usize;
                let dot =
                    (qa[i] * kv[0] + qa[i + 1] * kv[1]) + (qa[i + 2] * kv[2] + qa[i + 3] * kv[3]);
                let score = plane_sum(dot) * scale;
                let old = m[r as usize];
                let peak = select(score > old, score, old);
                let keep = f32::exp(old - peak);
                let p = f32::exp(score - peak);
                l[r as usize] = l[r as usize] * keep + p;
                #[unroll]
                for e in 0..4u32 {
                    let j = i + e as usize;
                    o[j] = o[j] * keep + p * kv[(4 + e) as usize];
                }
                m[r as usize] = peak;
            }
        }
        t += 1;
    }
    #[unroll]
    for r in 0..8u32 {
        #[unroll]
        for e in 0..4u32 {
            y[((row0 + r) * qw + h * D + lane * 4 + e) as usize] =
                o[(r * 4 + e) as usize] / l[r as usize];
        }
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
    let (q, k, v) = (buffer!(f32, 0), buffer!(f32, 1), buffer!(f32, 2));
    let mut y = buffer!(f32, 3);
    let s = buffer!(u32, 4);
    attn::expand(scope, &q, &k, &v, &mut y, &s);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal FP32 attention"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal FP32 attention source"))
}
