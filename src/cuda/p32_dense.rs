use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;

// Match dense_prefill16's separate product and add rounding. Loads need 16-byte
// alignment and K divisible by 16: an odd count of 8-wide chunks repeats the last.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn prefill16_q4(
    w: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    r: &[f32],
    y: &mut [f32],
    k: u32,
    c: u32,
    _count: u32,
    fused: u32,
) {
    let tid = UNIT_POS_X;
    let col = CUBE_POS_X % (c / 16) * 16;
    let row = CUBE_POS_X / (c / 16) * 16;
    // Row starts in 16-byte units: 8 weights, 4 inputs.
    let wb = u64::cast_from(col + tid % 16) * u64::cast_from(k / 8);
    let mut xb = Array::<u64>::new(4usize);
    #[unroll]
    for i in 0..4u32 {
        xb[i as usize] = u64::cast_from(row + tid / 16 + 4 * i) * u64::cast_from(k / 4);
    }
    let mut acc = Array::<f32>::new(4usize);
    #[unroll]
    for i in 0..4u32 {
        acc[i as usize] = 0.0f32;
    }
    // Buffer b holds wv[b] and xv[8b + 2i + h], h the half of row i's 8 inputs.
    let mut wv = Array::<Vector<u32, Const<4>>>::new(2usize);
    let mut xv = Array::<Vector<f32, Const<4>>>::new(16usize);
    let n = k / 8;
    fetch4(w, x, &mut wv, &mut xv, wb, &xb, 0u32, 0u32);
    let mut i = 0u32;
    while i + 2 < n {
        fetch4(w, x, &mut wv, &mut xv, wb, &xb, i + 1, 1u32);
        use4(&wv, &xv, &mut acc, 0u32);
        fetch4(w, x, &mut wv, &mut xv, wb, &xb, i + 2, 0u32);
        use4(&wv, &xv, &mut acc, 1u32);
        i += 2;
    }
    fetch4(w, x, &mut wv, &mut xv, wb, &xb, n - 1, 1u32);
    use4(&wv, &xv, &mut acc, 0u32);
    use4(&wv, &xv, &mut acc, 1u32);
    #[unroll]
    for i in 0..4u32 {
        let out = ((row + tid / 16 + 4 * i) * c + col + tid % 16) as usize;
        let mut v = acc[i as usize];
        if fused & 1 != 0 {
            v = f32::max(v + r[out], 0.0f32);
        }
        y[out] = v;
    }
}

// Chunk q (8 k) of the thread's weight row and its four input rows into buffer `b`.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn fetch4(
    w: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    wv: &mut Array<Vector<u32, Const<4>>>,
    xv: &mut Array<Vector<f32, Const<4>>>,
    wb: u64,
    xb: &Array<u64>,
    q: u32,
    #[comptime] b: u32,
) {
    wv[b as usize] = w[(wb + u64::cast_from(q)) as usize];
    #[unroll]
    for i in 0..4u32 {
        let at = xb[i as usize] + u64::cast_from(2 * q);
        xv[(8 * b + 2 * i) as usize] = x[at as usize];
        xv[(8 * b + 2 * i + 1) as usize] = x[(at + 1) as usize];
    }
}

// Buffer b's 8 k in order: weight j is the low half of word j / 2 when j is even, the high half when odd,
// widened by placing it in a float's top 16 bits; then one product and one add per row.
#[cube(no_debug_symbols)]
fn use4(
    wv: &Array<Vector<u32, Const<4>>>,
    xv: &Array<Vector<f32, Const<4>>>,
    acc: &mut Array<f32>,
    #[comptime] b: u32,
) {
    let pw = wv[b as usize];
    #[unroll]
    for j in 0..8u32 {
        let word = pw.extract(comptime![(j / 2) as usize]);
        let wj = if comptime![j % 2 == 1] {
            f32::reinterpret(word & 0xffff0000u32)
        } else {
            f32::reinterpret(word << 16u32)
        };
        #[unroll]
        for i in 0..4u32 {
            let a = xv[(8 * b + 2 * i + j / 4) as usize].extract(comptime![(j % 4) as usize]);
            acc[i as usize] += wj * a;
        }
    }
}

pub(super) const ENTRY: &std::ffi::CStr = c"dense_prefill16_q4";

pub(super) fn supports(rows: usize, inputs: usize, outputs: usize, w: u64, x: u64) -> bool {
    (rows, inputs, outputs) == (32, 1536, 1536) && w.is_multiple_of(16) && x.is_multiple_of(16)
}

// The kernel's text, with the fixture's eight parameters (w, x, r, y, k, c, count, flags), and its
// dynamic shared memory bytes (none).
pub(super) fn source() -> Result<(CString, u32)> {
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(64).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(ENTRY.to_str().unwrap()),
    );
    let s = &b.scope;
    // r and y bind as peer buffers, which the CUDA backend emits without __restrict__, so r loads with a plain
    // ld.global as the fixture's does and the form may run in place (r = y). A fork change to peer lowering would
    // change those loads; no PTX hash test exists, so `r_and_y_lower_without_restrict` checks the signature.
    macro_rules! view {
        ($ty:ty, $slot:literal) => {
            view!($ty, s.global($slot, None, <$ty>::__expand_as_type(s)))
        };
        ($ty:ty, peer $slot:literal) => {
            view!($ty, s.peer_global($slot, <$ty>::__expand_as_type(s)))
        };
        ($ty:ty, $buffer:expr) => {
            slice::from_raw_parts::<$ty>(
                s,
                $buffer,
                0usize.into_expand(s),
                usize::MAX.into_expand(s),
            )
        };
    }
    use cubecl::ir::FuncOpExt;
    macro_rules! arg {
        () => {{
            let id = s
                .state()
                .entry_func
                .push_argument(s.ctx(), u32::__expand_as_type(s));
            s.kernel_arg(id).into()
        }};
    }
    let (w, x, r, mut y) = (
        view!(Vector<u32, Const<4>>, 0),
        view!(Vector<f32, Const<4>>, 1),
        view!(f32, peer 2),
        view!(f32, peer 3),
    );
    let (k, c, count, f) = (arg!(), arg!(), arg!(), arg!());
    prefill16_q4::expand(s, &w, &x, &r, &mut y, k, c, count, f);
    let lowered = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA P32 dense"))?;
    let shared = lowered.shared_memory_size as u32;
    let source = CString::new(lowered.source)
        .map_err(|_| Error::Invalid("invalid CUDA P32 dense source"))?;
    Ok((source, shared))
}

// Every output of rows x c on the host in four orders: [stock, fma, descending, slabs]. Stock is the fixture's
// order: 0, then a rounded product and a rounded add per k ascending. The controls: each step one FMA; the
// same steps over k descending; and 32-wide slabs summed alone, then added in order.
#[cfg(test)]
fn orders(w: &[u16], x: &[f32], k: usize, c: usize) -> [Vec<f32>; 4] {
    let mut out: [Vec<f32>; 4] = Default::default();
    for xr in x.chunks(k) {
        for n in 0..c {
            let wr = &w[n * k..(n + 1) * k];
            let wf = |j: usize| f32::from_bits(u32::from(wr[j]) << 16);
            let stock = (0..k).fold(0.0f32, |s, j| s + wf(j) * xr[j]);
            let fma = (0..k).fold(0.0f32, |s, j| wf(j).mul_add(xr[j], s));
            let desc = (0..k).rev().fold(0.0f32, |s, j| s + wf(j) * xr[j]);
            let slabs = (0..k)
                .step_by(32)
                .map(|b| (b..b + 32).fold(0.0f32, |s, j| s + wf(j) * xr[j]))
                .fold(0.0f32, |s, v| s + v);
            for (o, v) in out.iter_mut().zip([stock, fma, desc, slabs]) {
                o.push(v);
            }
        }
    }
    out
}

#[cfg(test)]
#[test]
fn p32_dense_order_controls_differ_on_the_test_data() {
    use super::sm75_tests::{pattern, sample};
    let w = pattern(17 * 1536, 37);
    let x: Vec<_> = (0..32 * 1536).map(sample).collect();
    let [stock, rest @ ..] = orders(&w, &x, 1536, 17);
    let differ = rest.map(|o| {
        o.iter()
            .zip(&stock)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
    });
    assert!(differ.iter().all(|&d| d > 0), "{differ:?}");
}

#[cfg(test)]
#[test]
fn supports_only_whole_aligned_tiles() {
    assert!(supports(32, 1536, 1536, 0x1000, 0x2000));
    assert!(!supports(32, 1536, 256, 0x1000, 0x2000));
    assert!(!supports(16, 1536, 1536, 0x1000, 0x2000));
    for (rows, inputs, outputs) in [
        (0, 1536, 1536),
        (31, 1536, 1536),
        (40, 1536, 1536),
        (32, 0, 1536),
        (32, 1528, 1536),
        (32, 1544, 1536),
        (32, 8, 1536),
        (32, 1536, 0),
        (32, 1536, 1544),
        (32, 1536, 8),
        (1 << 16, 1536, 1 << 16),
    ] {
        assert!(!supports(rows, inputs, outputs, 0x1000, 0x2000));
    }
    for (w, x) in [
        (0x1008, 0x2000),
        (0x1002, 0x2000),
        (0x1000, 0x2008),
        (0x1000, 0x2004),
    ] {
        assert!(!supports(32, 1536, 1536, w, x));
    }
}

// In the kernel's signature, w and x (its first two parameters) are __restrict__ and r and y (the next two, the
// peer buffers) are not; the four scalars follow.
#[cfg(test)]
#[test]
fn r_and_y_lower_without_restrict() -> Result<()> {
    let (text, _) = source()?;
    let text = text.to_str().unwrap();
    let open = text.find("dense_prefill16_q4(").unwrap() + "dense_prefill16_q4(".len();
    let params: Vec<&str> = text[open..open + text[open..].find(')').unwrap()]
        .split(", ")
        .collect();
    assert_eq!(params.len(), 8, "{params:?}");
    let restrict: Vec<bool> = params.iter().map(|p| p.contains("__restrict__")).collect();
    assert_eq!(
        restrict,
        [true, true, false, false, false, false, false, false],
        "{params:?}"
    );
    Ok(())
}
