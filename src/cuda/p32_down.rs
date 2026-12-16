use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;

// Each slab rounds one ascending FMA chain into partials[32*z + row]. Merge in slab
// order, not a tree. Peer buffers keep NVVM from assuming restricted pointers.
#[cube(no_debug_symbols)]
fn split32_r(
    x: &[Vector<f32, Const<4>>],
    w: &[Vector<u16, Const<4>>],
    partials: &mut [Vector<f32, Const<4>>],
    k: u32,
    n: u32,
) {
    let mut xs = Shared::<[f32]>::new_aligned_slice(2 * 16 * 36usize, 16usize);
    let mut ws = Shared::<[f32]>::new_aligned_slice(2 * 16 * 68usize, 16usize);
    let t = UNIT_POS_X;
    let row = t / 16 * 4;
    let col = t % 16 * 4;
    let span = k / CUBE_COUNT_Z;
    let off = CUBE_POS_Z * span;
    let first = CUBE_POS_Y * 64;
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for e in 0..16u32 {
        acc[e as usize] = 0.0f32;
    }
    let mut xv = Array::<Vector<f32, Const<4>>>::new(1usize);
    let mut wv = Array::<Vector<u16, Const<4>>>::new(2usize);
    split_load(x, w, &mut xv, &mut wv, t, k, off, first);
    split_store(&mut xs, &mut ws, &xv, &wv, t, 0u32);
    sync_cube();
    let mut bank = 0u32;
    let mut base = 0u32;
    while base + 16 < span {
        split_load(x, w, &mut xv, &mut wv, t, k, off + base + 16, first);
        split_compute(&xs, &ws, &mut acc, row, col, bank);
        split_store(&mut xs, &mut ws, &xv, &wv, t, bank ^ 1);
        sync_cube();
        bank ^= 1;
        base += 16;
    }
    split_compute(&xs, &ws, &mut acc, row, col, bank);
    #[unroll]
    for i in 0..4u32 {
        let mut v = Vector::<f32, Const<4>>::empty();
        v.insert(0usize, acc[(i * 4) as usize]);
        v.insert(1usize, acc[(i * 4 + 1) as usize]);
        v.insert(2usize, acc[(i * 4 + 2) as usize]);
        v.insert(3usize, acc[(i * 4 + 3) as usize]);
        partials[(((CUBE_POS_Z * 32 + row + i) * n + first + col) / 4) as usize] = v;
    }
}

#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn split_load(
    x: &[Vector<f32, Const<4>>],
    w: &[Vector<u16, Const<4>>],
    xv: &mut Array<Vector<f32, Const<4>>>,
    wv: &mut Array<Vector<u16, Const<4>>>,
    t: u32,
    k: u32,
    at: u32,
    first: u32,
) {
    let q = at / 4 + t % 4;
    xv[0] = x[(t / 4 * (k / 4) + q) as usize];
    #[unroll]
    for j in 0..2u32 {
        wv[j as usize] = w[((first + t / 4 + 32 * j) * (k / 4) + q) as usize];
    }
}

#[cube(no_debug_symbols)]
fn split_store(
    xs: &mut [f32],
    ws: &mut [f32],
    xv: &Array<Vector<f32, Const<4>>>,
    wv: &Array<Vector<u16, Const<4>>>,
    t: u32,
    bank: u32,
) {
    #[unroll]
    for h in 0..4u32 {
        let s = t % 4 * 4 + h;
        let m = s >> 3 << 3;
        xs[(bank * 576 + s * 36 + ((t / 4) ^ m)) as usize] = xv[0].extract(comptime![h as usize]);
        #[unroll]
        for j in 0..2u32 {
            ws[(bank * 1088 + s * 68 + ((t / 4 + 32 * j) ^ m)) as usize] = f32::reinterpret(
                u32::cast_from(wv[j as usize].extract(comptime![h as usize])) << 16,
            );
        }
    }
}

#[cube(no_debug_symbols)]
fn split_compute(xs: &[f32], ws: &[f32], acc: &mut Array<f32>, row: u32, col: u32, bank: u32) {
    #[unroll]
    for h in 0..16u32 {
        let m = h >> 3 << 3;
        let xb = bank * 576 + h * 36 + (row ^ m);
        let wb = bank * 1088 + h * 68 + (col ^ m);
        let mut b = Array::<f32>::new(4usize);
        #[unroll]
        for j in 0..4u32 {
            b[j as usize] = ws[(wb + j) as usize];
        }
        #[unroll]
        for i in 0..4u32 {
            let a = xs[(xb + i) as usize];
            #[unroll]
            for j in 0..4u32 {
                let e = (i * 4 + j) as usize;
                acc[e] = fma(a, b[j as usize], acc[e]);
            }
        }
    }
}

#[cube(no_debug_symbols)]
fn merge32(z: &[Vector<f32, Const<4>>], y: &mut [Vector<f32, Const<4>>], n: u32, splits: u32) {
    let i = CUBE_POS_X * 256 + UNIT_POS_X;
    let first = z[i as usize];
    let mut a = Array::<f32>::new(4usize);
    #[unroll]
    for c in 0..4u32 {
        a[c as usize] = first.extract(comptime![c as usize]);
    }
    let mut j = 1u32;
    while j < splits {
        let v = z[(i + j * 8 * n) as usize];
        #[unroll]
        for c in 0..4u32 {
            a[c as usize] += v.extract(comptime![c as usize]);
        }
        j += 1;
    }
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, a[0]);
    out.insert(1usize, a[1]);
    out.insert(2usize, a[2]);
    out.insert(3usize, a[3]);
    y[i as usize] = out;
}

pub(super) const SPLIT: &std::ffi::CStr = c"split32_r";
pub(super) const MERGE: &std::ffi::CStr = c"merge32";
pub(super) const SPLITS: u32 = 8;
pub(super) const BYTES: usize = SPLITS as usize * 32 * 1536 * size_of::<f32>();

use super::{dense, Allocation, BatchKernel, Handle, Workspace};
use std::sync::Arc;

pub(super) struct Down {
    split: (Arc<BatchKernel>, u32),
    merge: Arc<BatchKernel>,
}

impl Down {
    pub(super) fn load() -> Result<Self> {
        Ok(Self {
            split: dense::load(dense::Kernel::Split)?,
            merge: dense::load(dense::Kernel::Merge)?.0,
        })
    }

    pub(super) unsafe fn run(
        &self,
        ws: &Workspace,
        x: &Allocation,
        w: &Allocation,
        y: &mut Allocation,
    ) -> Result<bool> {
        let p = ws
            .partials
            .as_ref()
            .filter(|p| p.bytes >= BYTES)
            .ok_or(Error::Invalid("CUDA P32 down scratch not reserved"))?;
        let (k, n, splits) = (8960u32, 1536u32, SPLITS);
        if !supports(32, k as usize, n as usize, [x.ptr, w.ptr, p.ptr, y.ptr])
            || !scratch_disjoint(
                (p.ptr, p.bytes),
                [(x.ptr, x.bytes), (w.ptr, w.bytes), (y.ptr, y.bytes)],
            )
        {
            return Ok(false);
        }
        let mut split = [
            &raw const x.ptr as Handle,
            &raw const w.ptr as Handle,
            &raw const p.ptr as Handle,
            &raw const k as Handle,
            &raw const n as Handle,
        ];
        let mut merge = [
            &raw const p.ptr as Handle,
            &raw const y.ptr as Handle,
            &raw const n as Handle,
            &raw const splits as Handle,
        ];
        let launch = ws.context.api.launch;
        super::check(
            unsafe {
                launch(
                    self.split.0.function,
                    1,
                    n / 64,
                    splits,
                    128,
                    1,
                    1,
                    self.split.1,
                    ws.stream,
                    split.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel split32_r",
        )?;
        super::check(
            unsafe {
                launch(
                    self.merge.function,
                    n / 32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ws.stream,
                    merge.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel merge32",
        )?;
        Ok(true)
    }
}

// Each 1120-element slab must contain whole 16-element steps. Loads are float4 and ushort4.
pub(super) fn supports(
    rows: usize,
    inputs: usize,
    outputs: usize,
    [x, w, partials, y]: [u64; 4],
) -> bool {
    (rows, inputs, outputs) == (32, 8960, 1536)
        && x.is_multiple_of(16)
        && w.is_multiple_of(8)
        && partials.is_multiple_of(16)
        && y.is_multiple_of(16)
}

// Whether the partials scratch, (base, bytes), shares no byte with x, the weights or y, each (base, bytes).
// split32_r writes the scratch while it reads x and the weights, and merge32 reads it while it writes y, so any
// overlap changes the result. Ranges that only touch are disjoint; a range past u64 is refused. A dispatch must
// call this with its allocations' lengths, alongside `supports`.
pub(super) fn scratch_disjoint(scratch: (u64, usize), others: [(u64, usize); 3]) -> bool {
    let end = |(base, bytes): (u64, usize)| base.checked_add(bytes as u64);
    let Some(last) = end(scratch) else {
        return false;
    };
    others
        .into_iter()
        .all(|o| end(o).is_some_and(|e| e <= scratch.0 || last <= o.0))
}

pub(super) fn source(split: bool) -> Result<(CString, u32)> {
    let entry = if split { SPLIT } else { MERGE };
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(if split { 128 } else { 256 }).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(entry.to_str().unwrap()),
    );
    let s = &b.scope;
    macro_rules! view {
        ($ty:ty, $slot:literal) => {
            slice::from_raw_parts::<$ty>(
                s,
                s.peer_global($slot, <$ty>::__expand_as_type(s)),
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
    type F4 = Vector<f32, Const<4>>;
    type W4 = Vector<u16, Const<4>>;
    if split {
        let (x, w, mut p) = (view!(F4, 0), view!(W4, 1), view!(F4, 2));
        let (k, n) = (arg!(), arg!());
        split32_r::expand(s, &x, &w, &mut p, k, n);
    } else {
        let (z, mut y) = (view!(F4, 0), view!(F4, 1));
        let (n, splits) = (arg!(), arg!());
        merge32::expand(s, &z, &mut y, n, splits);
    }
    let lowered = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA P32 down"))?;
    let shared = lowered.shared_memory_size as u32;
    let source =
        CString::new(lowered.source).map_err(|_| Error::Invalid("invalid CUDA P32 down source"))?;
    Ok((source, shared))
}

// One output's 8 slab sums in the fixtures' order: slab z is 0, then one FMA per k ascending over
// 1120z..1120z+1119.
#[cfg(test)]
fn slab_sums(x: &[f32], w: &[u16]) -> [f32; 8] {
    std::array::from_fn(|z| {
        (1120 * z..1120 * z + 1120).fold(0.0f32, |s, k| {
            x[k].mul_add(f32::from_bits(u32::from(w[k]) << 16), s)
        })
    })
}

// The merges of 8 slab sums: [fixture, reversed, tree]. The fixture's merge32 is ((p0 + p1) + p2) + ... + p7;
// the wrong ones add p7 first down to p0, and pairwise ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)).
#[cfg(test)]
fn merges(p: [f32; 8]) -> [f32; 3] {
    let tree = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    [
        p[1..].iter().fold(p[0], |a, &v| a + v),
        p[..7].iter().rev().fold(p[7], |a, &v| a + v),
        tree,
    ]
}

// Two more wrong orders over the whole row: one FMA chain over all 8960 k (no split), and each slab over k
// descending then merged as the fixture does.
#[cfg(test)]
fn chain_orders(x: &[f32], w: &[u16]) -> [f32; 2] {
    let term = |k: usize| (x[k], f32::from_bits(u32::from(w[k]) << 16));
    let whole = (0..8960).fold(0.0f32, |s, k| {
        let (a, b) = term(k);
        a.mul_add(b, s)
    });
    let p: [f32; 8] = std::array::from_fn(|z| {
        (1120 * z..1120 * z + 1120).rev().fold(0.0f32, |s, k| {
            let (a, b) = term(k);
            a.mul_add(b, s)
        })
    });
    [whole, merges(p)[0]]
}

#[cfg(test)]
#[test]
fn p32_down_order_controls_differ_on_the_test_data() {
    use super::sm75_tests::{pattern, sample};
    let x: Vec<_> = (0..32 * 8960).map(sample).collect();
    let w = pattern(17 * 8960, 37);
    let (mut n, mut differ) = (0, [0usize; 4]);
    for xr in x.as_chunks::<8960>().0 {
        for wr in w.as_chunks::<8960>().0 {
            let [want, rev, tree] = merges(slab_sums(xr, wr));
            let [whole, desc] = chain_orders(xr, wr);
            n += 1;
            for (d, v) in differ.iter_mut().zip([rev, tree, whole, desc]) {
                *d += usize::from(v.to_bits() != want.to_bits());
            }
        }
    }
    assert!(differ.iter().all(|&d| d * 4 > n), "{differ:?} of {n}");
}

#[cfg(test)]
#[test]
fn scratch_disjoint_refuses_any_overlap() {
    let s = (0x10000u64, 0x1000usize);
    let far = (0x40000u64, 0x100usize);
    for o in [(0xf000, 0x1000), (0x11000, 0x100), (0x0, 0x100)] {
        assert!(scratch_disjoint(s, [o, far, far]), "{o:x?}");
        assert!(scratch_disjoint(s, [far, far, o]), "{o:x?}");
    }
    for o in [
        (0xf000, 0x1001),
        (0x10fff, 0x10),
        (0x10000, 0x1000),
        (0x10800, 0x10),
        (0x8000, 0x10000),
        (u64::MAX - 8, 0x100),
    ] {
        for at in 0..3 {
            let mut others = [far; 3];
            others[at] = o;
            assert!(!scratch_disjoint(s, others), "{o:x?} at {at}");
        }
    }
    assert!(!scratch_disjoint((u64::MAX - 8, 0x100), [far; 3]));
}

#[cfg(test)]
#[test]
fn supports_only_p32_down() {
    let ok = [0x1000, 0x2008, 0x3000, 0x4000];
    assert!(supports(32, 8960, 1536, ok));
    for (rows, inputs, outputs) in [
        (31, 8960, 1536),
        (33, 8960, 1536),
        (64, 8960, 1536),
        (1, 8960, 1536),
        (32, 8832, 1536),
        (32, 9088, 1536),
        (32, 8960, 1472),
        (32, 8960, 1600),
        (32, 1536, 8960),
    ] {
        assert!(!supports(rows, inputs, outputs, ok));
    }
    for at in [
        [0x1008, 0x2000, 0x3000, 0x4000],
        [0x1000, 0x2004, 0x3000, 0x4000],
        [0x1000, 0x2000, 0x3008, 0x4000],
        [0x1000, 0x2000, 0x3000, 0x4004],
    ] {
        assert!(!supports(32, 8960, 1536, at));
    }
}
