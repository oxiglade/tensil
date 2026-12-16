use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;

// Keep gated32's ascending FMA order across 32-wide slabs. Gate and up share
// a 132-float padded row with column swizzle col ^ (4 * (s / 8)).
#[cube(no_debug_symbols)]
fn gated32_g4(
    x: &[Vector<f32, Const<4>>],
    gate: &[Vector<u16, Const<4>>],
    up: &[Vector<u16, Const<4>>],
    y: &mut [f32],
) {
    let mut xs = Shared::<[f32]>::new_aligned_slice(32 * 36usize, 16usize);
    let mut ws = Shared::<[f32]>::new_aligned_slice(32 * 132usize, 16usize);
    let t = UNIT_POS_X;
    let row = t / 16 * 4;
    let col = t % 16 * 4;
    let first = CUBE_POS_X * 64;
    let mut ga = Array::<f32>::new(16usize);
    let mut ua = Array::<f32>::new(16usize);
    #[unroll]
    for e in 0..16u32 {
        ga[e as usize] = 0.0f32;
        ua[e as usize] = 0.0f32;
    }
    let mut xv = Array::<Vector<f32, Const<4>>>::new(2usize);
    let mut wv = Array::<Vector<u16, Const<4>>>::new(8usize);
    g4_load(x, gate, up, &mut xv, &mut wv, t, first, 0u32);
    g4_store(&mut xs, &mut ws, &xv, &wv, t);
    sync_cube();
    let mut z = 0u32;
    while z + 32 < 1536 {
        g4_load(x, gate, up, &mut xv, &mut wv, t, first, z + 32);
        g4_compute(&xs, &ws, &mut ga, &mut ua, row, col);
        sync_cube();
        g4_store(&mut xs, &mut ws, &xv, &wv, t);
        sync_cube();
        z += 32;
    }
    g4_compute(&xs, &ws, &mut ga, &mut ua, row, col);
    #[unroll]
    for i in 0..4u32 {
        #[unroll]
        for j in 0..4u32 {
            let v = ga[(i * 4 + j) as usize];
            let e = f32::exp(-f32::abs(v));
            let one = 1.0f32;
            y[((row + i) * 8960 + first + col + j) as usize] =
                (v * (select(v < 0.0, e, one) / (one + e))) * ua[(i * 4 + j) as usize];
        }
    }
}

#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn g4_load(
    x: &[Vector<f32, Const<4>>],
    gate: &[Vector<u16, Const<4>>],
    up: &[Vector<u16, Const<4>>],
    xv: &mut Array<Vector<f32, Const<4>>>,
    wv: &mut Array<Vector<u16, Const<4>>>,
    t: u32,
    first: u32,
    base: u32,
) {
    let q = base / 4 + t % 8;
    #[unroll]
    for h in 0..2u32 {
        xv[h as usize] = x[((t / 8 + 16 * h) * 384 + q) as usize];
    }
    #[unroll]
    for i in 0..8u32 {
        let at = ((first + (t / 8 + 16 * i) % 64) * 384 + q) as usize;
        if i < 4 {
            wv[i as usize] = gate[at];
        } else {
            wv[i as usize] = up[at];
        }
    }
}

#[cube(no_debug_symbols)]
fn g4_store(
    xs: &mut [f32],
    ws: &mut [f32],
    xv: &Array<Vector<f32, Const<4>>>,
    wv: &Array<Vector<u16, Const<4>>>,
    t: u32,
) {
    g4_store_k(xs, ws, xv, wv, t, 0usize);
    g4_store_k(xs, ws, xv, wv, t, 1usize);
    g4_store_k(xs, ws, xv, wv, t, 2usize);
    g4_store_k(xs, ws, xv, wv, t, 3usize);
}

#[cube(no_debug_symbols)]
fn g4_store_k(
    xs: &mut [f32],
    ws: &mut [f32],
    xv: &Array<Vector<f32, Const<4>>>,
    wv: &Array<Vector<u16, Const<4>>>,
    t: u32,
    #[comptime] e: usize,
) {
    let s = t % 8 * 4 + e as u32;
    let m = s >> 3 << 2;
    #[unroll]
    for h in 0..2u32 {
        xs[(s * 36 + ((t / 8 + 16 * h) ^ m)) as usize] = xv[h as usize].extract(e);
    }
    #[unroll]
    for i in 0..8u32 {
        ws[(s * 132 + ((t / 8 + 16 * i) ^ m)) as usize] =
            f32::reinterpret(u32::cast_from(wv[i as usize].extract(e)) << 16);
    }
}

#[cube(no_debug_symbols)]
fn g4_compute(
    xs: &[f32],
    ws: &[f32],
    ga: &mut Array<f32>,
    ua: &mut Array<f32>,
    row: u32,
    col: u32,
) {
    // NVVM merges the scalar reads into float4 loads. An explicit float4 view costs more registers.
    #[unroll]
    for s in 0..32u32 {
        let m = s >> 3 << 2;
        let (xb, gb) = (s * 36 + (row ^ m), s * 132 + (col ^ m));
        let mut xa = Vector::<f32, Const<4>>::empty();
        let mut gw = Vector::<f32, Const<4>>::empty();
        let mut uw = Vector::<f32, Const<4>>::empty();
        xa.insert(0usize, xs[xb as usize]);
        xa.insert(1usize, xs[(xb + 1) as usize]);
        xa.insert(2usize, xs[(xb + 2) as usize]);
        xa.insert(3usize, xs[(xb + 3) as usize]);
        gw.insert(0usize, ws[gb as usize]);
        gw.insert(1usize, ws[(gb + 1) as usize]);
        gw.insert(2usize, ws[(gb + 2) as usize]);
        gw.insert(3usize, ws[(gb + 3) as usize]);
        uw.insert(0usize, ws[(gb + 64) as usize]);
        uw.insert(1usize, ws[(gb + 65) as usize]);
        uw.insert(2usize, ws[(gb + 66) as usize]);
        uw.insert(3usize, ws[(gb + 67) as usize]);
        g4_fma(ga, ua, xa, gw, uw, 0usize);
        g4_fma(ga, ua, xa, gw, uw, 1usize);
        g4_fma(ga, ua, xa, gw, uw, 2usize);
        g4_fma(ga, ua, xa, gw, uw, 3usize);
    }
}

#[cube(no_debug_symbols)]
fn g4_fma(
    ga: &mut Array<f32>,
    ua: &mut Array<f32>,
    xa: Vector<f32, Const<4>>,
    gw: Vector<f32, Const<4>>,
    uw: Vector<f32, Const<4>>,
    #[comptime] i: usize,
) {
    let a = xa.extract(i);
    let at = i * 4;
    ga[at] = fma(a, gw.extract(0usize), ga[at]);
    ua[at] = fma(a, uw.extract(0usize), ua[at]);
    ga[at + 1] = fma(a, gw.extract(1usize), ga[at + 1]);
    ua[at + 1] = fma(a, uw.extract(1usize), ua[at + 1]);
    ga[at + 2] = fma(a, gw.extract(2usize), ga[at + 2]);
    ua[at + 2] = fma(a, uw.extract(2usize), ua[at + 2]);
    ga[at + 3] = fma(a, gw.extract(3usize), ga[at + 3]);
    ua[at + 3] = fma(a, uw.extract(3usize), ua[at + 3]);
}

// Whether gated32_g4 serves a gated launch: it is written for exactly 32 rows of 1536 inputs against 8960 gate
// and 8960 up outputs (grid 140, no bounds checks), loads x 16 bytes and the weights 8 bytes at a time, and so
// needs those base addresses aligned (each row's stride is a multiple of both). CubeCL marks all four pointers
// __restrict__, so y must not overlap x, gate or up. A dispatch must call this.
pub(super) fn g4_supports(
    rows: usize,
    inputs: usize,
    outputs: usize,
    x: u64,
    gate: u64,
    up: u64,
) -> bool {
    (rows, inputs, outputs) == (32, 1536, 8960)
        && x.is_multiple_of(16)
        && gate.is_multiple_of(8)
        && up.is_multiple_of(8)
}

// gated32_g4's text and its dynamic shared memory bytes (21,504), with gated32's four parameters (x, gate, up,
// y). Grid 140, block 128.
pub(super) fn g4_source() -> Result<(CString, u32)> {
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("gated32_g4"),
    );
    let s = &b.scope;
    macro_rules! view {
        ($ty:ty, $slot:literal) => {
            slice::from_raw_parts::<$ty>(
                s,
                s.global($slot, None, <$ty>::__expand_as_type(s)),
                0usize.into_expand(s),
                usize::MAX.into_expand(s),
            )
        };
    }
    type F4 = Vector<f32, Const<4>>;
    type W4 = Vector<u16, Const<4>>;
    let (x, gate, up, mut y) = (view!(F4, 0), view!(W4, 1), view!(W4, 2), view!(f32, 3));
    gated32_g4::expand(s, &x, &gate, &up, &mut y);
    let kernel = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA gated32_g4"))?;
    let shared = kernel.shared_memory_size as u32;
    let source = CString::new(kernel.source)
        .map_err(|_| Error::Invalid("invalid CUDA gated32_g4 source"))?;
    Ok((source, shared))
}

// The fixture's order for one output (x row r, weight row o): 0, then one FMA per k ascending. Wrong orders: k
// descending, and the 48 slabs of 32 each summed alone, then added in order.
#[cfg(test)]
fn g4_orders(x: &[f32], w: &[u16]) -> [f32; 3] {
    let term = |k: usize| (x[k], f32::from_bits(u32::from(w[k]) << 16));
    let up = (0..1536).fold(0.0f32, |s, k| {
        let (x, w) = term(k);
        x.mul_add(w, s)
    });
    let down = (0..1536).rev().fold(0.0f32, |s, k| {
        let (x, w) = term(k);
        x.mul_add(w, s)
    });
    let slabs = (0..48).fold(0.0f32, |s, z| {
        s + (32 * z..32 * z + 32).fold(0.0f32, |t, k| {
            let (x, w) = term(k);
            x.mul_add(w, t)
        })
    });
    [up, down, slabs]
}

#[cfg(test)]
#[test]
fn g4_order_controls_differ_on_the_test_data() {
    use super::sm75_tests::{pattern, sample};
    let x: Vec<_> = (0..32 * 1536).map(sample).collect();
    let (mut n, mut down, mut slabs) = (0, 0, 0);
    for seed in [19, 71] {
        let w = pattern(17 * 1536, seed);
        for row in x.as_chunks::<1536>().0 {
            for col in w.as_chunks::<1536>().0 {
                let [a, d, s] = g4_orders(row, col);
                n += 1;
                down += usize::from(a.to_bits() != d.to_bits());
                slabs += usize::from(a.to_bits() != s.to_bits());
            }
        }
    }
    assert!(down * 4 > n && slabs * 4 > n, "{down} {slabs} of {n}");
}

#[cfg(test)]
#[test]
fn g4_supports_only_its_shape() {
    assert!(g4_supports(32, 1536, 8960, 0x1000, 0x2008, 0x3008));
    for (rows, inputs, outputs) in [
        (31, 1536, 8960),
        (33, 1536, 8960),
        (64, 1536, 8960),
        (32, 1535, 8960),
        (32, 1568, 8960),
        (32, 1536, 8896),
        (32, 1536, 9024),
        (1, 1536, 8960),
    ] {
        assert!(!g4_supports(rows, inputs, outputs, 0x1000, 0x2000, 0x3000));
    }
    for (x, gate, up) in [
        (0x1008, 0x2000, 0x3000),
        (0x1004, 0x2000, 0x3000),
        (0x1000, 0x2004, 0x3000),
        (0x1000, 0x2000, 0x3002),
    ] {
        assert!(!g4_supports(32, 1536, 8960, x, gate, up));
    }
}
