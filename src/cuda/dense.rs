use super::BatchKernel;
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;
use std::sync::{Arc, Mutex, Weak};

#[cube(no_debug_symbols)]
fn bf16(bits: u16) -> f32 {
    f32::reinterpret(u32::cast_from(bits) << 16)
}

// The stock `project<R, C>` behind `dense_prefill` (8x16) and `dense_decode` (1x128): 128 threads, R rows
// by C outputs per block, products added in ascending K over 32-wide slabs staged in shared memory.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn project(
    w: &[u16],
    x: &[f32],
    r: &[f32],
    y: &mut [f32],
    inputs: u32,
    outputs: u32,
    count: u32,
    fused: u32,
    #[comptime] rr: u32,
    #[comptime] cc: u32,
) {
    let mut ws = Shared::<[f32]>::new_slice((cc * 33) as usize);
    let mut xs = Shared::<[f32]>::new_slice((rr * 33) as usize);
    let tid = UNIT_POS_X;
    let lane = tid % 32;
    let warp = tid / 32;
    let cols = (outputs - 1) / cc + 1;
    let rows = count / outputs;
    let col = CUBE_POS_X % cols * cc;
    let row = CUBE_POS_X / cols * rr;
    let mine = tid % cc < outputs - col && tid / cc < rows - row;
    let mut sum = 0.0f32;
    let mut k = 0u32;
    loop {
        let n = u32::min(inputs - k, 32);
        let mut c = warp;
        while c < cc {
            if c < outputs - col && lane < n {
                let at =
                    u64::cast_from(col + c) * u64::cast_from(inputs) + u64::cast_from(k + lane);
                ws[(c * 33 + lane) as usize] = bf16(w[at as usize]);
            }
            c += 4;
        }
        let mut q = warp;
        while q < rr {
            if q < rows - row && lane < n {
                let at =
                    u64::cast_from(row + q) * u64::cast_from(inputs) + u64::cast_from(k + lane);
                xs[(q * 33 + lane) as usize] = x[at as usize];
            }
            q += 4;
        }
        sync_cube();
        if mine {
            let (wb, xb) = (tid % cc * 33, tid / cc * 33);
            if n == 32 {
                #[unroll]
                for j in 0..32u32 {
                    sum += ws[(wb + j) as usize] * xs[(xb + j) as usize];
                }
            } else {
                let mut j = 0u32;
                while j < n {
                    sum += ws[(wb + j) as usize] * xs[(xb + j) as usize];
                    j += 1;
                }
            }
        }
        if n == inputs - k {
            break;
        }
        sync_cube();
        k += 32;
    }
    if mine {
        let i = ((row + tid / cc) * outputs + col + tid % cc) as usize;
        if fused & 1 != 0 {
            sum = f32::max(sum + r[i], 0.0f32);
        }
        y[i] = sum;
    }
}

// The stock `dense_prefill16`: 16 rows by 16 outputs per block of 128, two sums per thread, rows t/16 and
// 8 + t/16. The launch only takes it when 32 divides K and 16 divides the outputs and the rows.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn prefill16(
    w: &[u16],
    x: &[f32],
    r: &[f32],
    y: &mut [f32],
    k: u32,
    c: u32,
    _count: u32,
    fused: u32,
) {
    let mut ws = Shared::<[f32]>::new_slice(16 * 33usize);
    let mut xs = Shared::<[f32]>::new_slice(16 * 33usize);
    let tid = UNIT_POS_X;
    let lane = tid % 32;
    let col = CUBE_POS_X % (c / 16) * 16;
    let row = CUBE_POS_X / (c / 16) * 16;
    let mut first = 0.0f32;
    let mut second = 0.0f32;
    let mut i = 0u32;
    while i < k {
        #[unroll]
        for s in 0..4u32 {
            let j = tid / 32 + 4 * s;
            let wa = u64::cast_from(col + j) * u64::cast_from(k) + u64::cast_from(i + lane);
            ws[(j * 33 + lane) as usize] = bf16(w[wa as usize]);
            let xa = u64::cast_from(row + j) * u64::cast_from(k) + u64::cast_from(i + lane);
            xs[(j * 33 + lane) as usize] = x[xa as usize];
        }
        sync_cube();
        #[unroll]
        for j in 0..32u32 {
            let a = ws[(tid % 16 * 33 + j) as usize];
            first += a * xs[(tid / 16 * 33 + j) as usize];
            second += a * xs[((8 + tid / 16) * 33 + j) as usize];
        }
        sync_cube();
        i += 32;
    }
    let out = (row + tid / 16) * c + col + tid % 16;
    if fused & 1 != 0 {
        first = f32::max(first + r[out as usize], 0.0f32);
        second = f32::max(second + r[(out + 8 * c) as usize], 0.0f32);
    }
    y[out as usize] = first;
    y[(out + 8 * c) as usize] = second;
}

// The stock `prefill32x64` (`tile32<32, 64>`): 32 rows by 64 outputs per block of 128, a 4x4 tile of
// explicit FMAs per thread in ascending K over 16-wide slabs. The launch takes it only for 1536x8960 and
// 8960x1536 at multiples of 32 rows.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn tile32(w: &[u16], x: &[f32], r: &[f32], y: &mut [f32], k: u32, c: u32, _count: u32, f: u32) {
    let mut a = Shared::<[f32]>::new_slice(16 * 33usize);
    let mut b = Shared::<[f32]>::new_slice(16 * 65usize);
    let t = UNIT_POS_X;
    let cx = CUBE_POS_X % (c / 64) * 64;
    let rx = CUBE_POS_X / (c / 64) * 32;
    let (rr, cc) = (t / 16, t % 16);
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for e in 0..16u32 {
        acc[e as usize] = 0.0f32;
    }
    let mut p = 0u32;
    while p < k {
        #[unroll]
        for s in 0..8u32 {
            let n = rr + 8 * s;
            let at = u64::cast_from(cx + n) * u64::cast_from(k) + u64::cast_from(p + cc);
            b[(cc * 65 + n) as usize] = bf16(w[at as usize]);
        }
        #[unroll]
        for s in 0..4u32 {
            let m = rr + 8 * s;
            let at = u64::cast_from(rx + m) * u64::cast_from(k) + u64::cast_from(p + cc);
            a[(cc * 33 + m) as usize] = x[at as usize];
        }
        sync_cube();
        #[unroll]
        for z in 0..16u32 {
            #[unroll]
            for i in 0..4u32 {
                let v = a[(z * 33 + rr + 8 * i) as usize];
                #[unroll]
                for j in 0..4u32 {
                    let e = (i * 4 + j) as usize;
                    acc[e] = fma(v, b[(z * 65 + cc + 16 * j) as usize], acc[e]);
                }
            }
        }
        sync_cube();
        p += 16;
    }
    #[unroll]
    for i in 0..4u32 {
        #[unroll]
        for j in 0..4u32 {
            let pos = ((rx + rr + 8 * i) * c + cx + cc + 16 * j) as usize;
            let mut v = acc[(i * 4 + j) as usize];
            if f & 1 != 0 {
                v = f32::max(v + r[pos], 0.0f32);
            }
            y[pos] = v;
        }
    }
}

// The stock `dense_decode_k`: one block of 256 per output, K in pairs strided by 256 with explicit FMAs, then
// stock's two shuffle-down trees. Only lane 0's sum is kept, and every lane it reads is in range, so the same
// adds through shared memory give its bits without a shuffle, whose mask need not cover the warp after the
// uneven K loop. Weights and inputs load as pairs, as stock's `ushort2` and `float2`.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn decode_k(
    w: &[Vector<u16, Const<2>>],
    x: &[Vector<f32, Const<2>>],
    r: &[f32],
    y: &mut [f32],
    k: u32,
    _c: u32,
    _count: u32,
    f: u32,
) {
    let mut lanes = Shared::<[f32]>::new_slice(256usize);
    let mut warps = Shared::<[f32]>::new_slice(8usize);
    let pairs = k / 2;
    let row = CUBE_POS_X;
    let tid = UNIT_POS_X;
    let base = u64::cast_from(row) * u64::cast_from(pairs);
    let mut sum = 0.0f32;
    let mut i = tid;
    while i < pairs {
        let wp = w[(base + u64::cast_from(i)) as usize];
        let xp = x[i as usize];
        sum = fma(bf16(wp.extract(0usize)), xp.extract(0usize), sum);
        sum = fma(bf16(wp.extract(1usize)), xp.extract(1usize), sum);
        i += 256;
    }
    lanes[tid as usize] = sum;
    sync_plane();
    let lane = tid % 32;
    #[unroll]
    for s in 0..5u32 {
        let d = 16 >> s;
        if lane < d {
            lanes[tid as usize] += lanes[(tid + d) as usize];
        }
        sync_plane();
    }
    if lane == 0 {
        warps[(tid / 32) as usize] = lanes[tid as usize];
    }
    sync_cube();
    if tid < 32 {
        #[unroll]
        for s in 0..3u32 {
            let d = 4 >> s;
            if tid < d {
                warps[tid as usize] += warps[(tid + d) as usize];
            }
            sync_plane();
        }
        if tid == 0 {
            let mut v = warps[0];
            if f & 1 != 0 {
                v = f32::max(v + r[row as usize], 0.0f32);
            }
            y[row as usize] = v;
        }
    }
}

// Every lane processes exactly three pairs, so both shuffle trees have full warps.
#[cfg(tensil_sm75_fast)]
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn decode1536(
    w: &[Vector<u16, Const<2>>],
    x: &[Vector<f32, Const<2>>],
    r: &[f32],
    y: &mut [f32],
    _k: u32,
    _c: u32,
    _count: u32,
    f: u32,
) {
    let mut warps = Shared::<[f32]>::new_slice(8usize);
    let tid = UNIT_POS_X;
    let row = CUBE_POS_X;
    let base = u64::cast_from(row) * 768;
    let mut sum = 0.0f32;
    #[unroll]
    for j in 0..3u32 {
        let i = tid + 256 * j;
        let wp = w[(base + u64::cast_from(i)) as usize];
        let xp = x[i as usize];
        sum = fma(bf16(wp.extract(0usize)), xp.extract(0usize), sum);
        sum = fma(bf16(wp.extract(1usize)), xp.extract(1usize), sum);
    }
    #[unroll]
    for s in 0..5u32 {
        sum += plane_shuffle_down(sum, 16u32 >> s);
    }
    if tid & 31u32 == 0 {
        warps[(tid / 32) as usize] = sum;
    }
    sync_cube();
    if tid < 32 {
        sum = 0.0f32;
        if tid < 8 {
            sum = warps[tid as usize];
        }
        #[unroll]
        for s in 0..3u32 {
            sum += plane_shuffle_down(sum, 4u32 >> s);
        }
        if tid == 0 {
            if f & 1 != 0 {
                sum = f32::max(sum + r[row as usize], 0.0f32);
            }
            y[row as usize] = sum;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kernel {
    Prefill,
    Decode,
    Prefill16,
    Prefill32x64,
    DecodeK,
    #[cfg(tensil_sm75_fast)]
    Decode1536,
    #[cfg(tensil_sm75_fast)]
    Q4,
    #[cfg(tensil_sm75_fast)]
    G4,
    #[cfg(tensil_p32_down)]
    Split,
    #[cfg(tensil_sm75_fast)]
    Score128,
    #[cfg(tensil_p32_down)]
    Merge,
}

impl Kernel {
    pub(super) fn entry(self) -> &'static std::ffi::CStr {
        match self {
            Kernel::Prefill => c"dense_prefill",
            Kernel::Decode => c"dense_decode",
            Kernel::Prefill16 => c"dense_prefill16",
            Kernel::Prefill32x64 => c"prefill32x64",
            Kernel::DecodeK => c"dense_decode_k",
            #[cfg(tensil_sm75_fast)]
            Kernel::Decode1536 => c"decode1536",
            #[cfg(tensil_sm75_fast)]
            Kernel::Q4 => super::p32_dense::ENTRY,
            #[cfg(tensil_sm75_fast)]
            Kernel::G4 => c"gated32_g4",
            #[cfg(tensil_p32_down)]
            Kernel::Split => super::p32_down::SPLIT,
            #[cfg(tensil_sm75_fast)]
            Kernel::Score128 => c"score128",
            #[cfg(tensil_p32_down)]
            Kernel::Merge => super::p32_down::MERGE,
        }
    }
}

// The text of one stock entry point, with stock's eight parameters (w, x, r, y, k, c, count, flags), and its
// dynamic shared memory bytes, which the launch must pass.
pub(super) fn source(kernel: Kernel) -> Result<(CString, u32)> {
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(match kernel {
                Kernel::DecodeK => 256,
                #[cfg(tensil_sm75_fast)]
                Kernel::Decode1536 => 256,
                _ => 128,
            })
            .into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(kernel.entry().to_str().unwrap()),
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
    // The four buffers in slot order, then stock's four scalars, then the kernel.
    macro_rules! kernel {
        ($w:ty, $x:ty, $f:ident $(, $comptime:expr)*) => {{
            let (w, x, r, mut y) = (view!($w, 0), view!($x, 1), view!(f32, 2), view!(f32, 3));
            let (k, c, count, f) = (arg!(), arg!(), arg!(), arg!());
            $f::expand(s, &w, &x, &r, &mut y, k, c, count, f $(, $comptime)*)
        }};
    }
    match kernel {
        Kernel::Prefill => kernel!(u16, f32, project, 8, 16),
        Kernel::Decode => kernel!(u16, f32, project, 1, 128),
        Kernel::Prefill16 => kernel!(u16, f32, prefill16),
        Kernel::Prefill32x64 => kernel!(u16, f32, tile32),
        Kernel::DecodeK => kernel!(Vector<u16, Const<2>>, Vector<f32, Const<2>>, decode_k),
        #[cfg(tensil_sm75_fast)]
        Kernel::Decode1536 => kernel!(Vector<u16, Const<2>>, Vector<f32, Const<2>>, decode1536),
        #[cfg(tensil_sm75_fast)]
        Kernel::Q4 => return super::p32_dense::source(),
        #[cfg(tensil_sm75_fast)]
        Kernel::G4 => return super::p32_gated::g4_source(),
        #[cfg(tensil_p32_down)]
        Kernel::Split | Kernel::Merge => return super::p32_down::source(kernel == Kernel::Split),
        #[cfg(tensil_sm75_fast)]
        Kernel::Score128 => return super::strided::score_source(),
    }
    let lowered = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA BF16 dense"))?;
    let shared = lowered.shared_memory_size as u32;
    let source = CString::new(lowered.source)
        .map_err(|_| Error::Invalid("invalid CUDA BF16 dense source"))?;
    Ok((source, shared))
}

#[cfg(test)]
thread_local!(static SELECTED: std::cell::RefCell<Vec<Kernel>> = const { std::cell::RefCell::new(Vec::new()) });

#[cfg(test)]
thread_local!(pub(super) static STOCK_DENSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

pub(super) fn stock() -> bool {
    #[cfg(test)]
    return STOCK_DENSE.get();
    #[cfg(not(test))]
    false
}

// The loaded kernel and its dynamic shared memory bytes. The text does not depend on the shape, so every
// plan shares one module per entry point while any plan holds it.
pub(super) fn load(kernel: Kernel) -> Result<(Arc<BatchKernel>, u32)> {
    #[cfg(test)]
    SELECTED.with_borrow_mut(|entries| entries.push(kernel));
    #[cfg(tensil_p32_down)]
    const COUNT: usize = Kernel::Merge as usize + 1;
    #[cfg(not(tensil_p32_down))]
    const COUNT: usize = Kernel::DecodeK as usize + 1;
    static CACHE: [Mutex<(Weak<BatchKernel>, u32)>; COUNT] =
        [const { Mutex::new((Weak::new(), 0)) }; COUNT];
    let mut cached = CACHE[kernel as usize].lock().unwrap();
    if let Some(loaded) = cached.0.upgrade() {
        return Ok((loaded, cached.1));
    }
    // Generated decode_k was slower on the GTX 1060 (C3-T). Tests still lower it for parity.
    let (loaded, shared) = if kernel == Kernel::DecodeK && !cfg!(test) {
        (BatchKernel::load(super::BF16_PTX, kernel.entry())?, 0)
    } else {
        let (text, shared) =
            source(kernel).inspect_err(super::nvrtc::diagnostic(kernel.entry(), "lower"))?;
        (super::nvrtc::load(&text, kernel.entry())?, shared)
    };
    #[cfg(test)]
    if matches!(
        kernel,
        Kernel::DecodeK
            | Kernel::Prefill
            | Kernel::Decode
            | Kernel::Prefill16
            | Kernel::Prefill32x64
    ) {
        assert_ne!(shared, 0, "stock {kernel:?} in generated parity arm");
    }
    *cached = (Arc::downgrade(&loaded), shared);
    Ok((loaded, shared))
}

// Generated against stock `bf16.cu` in the same process, bit for bit, through every generated entry point:
// decode at odd K and decode_k at even K (96, 1536 and 8960, whose 4480 pairs leave half the threads one
// pair short), the 8x16 prefill on rows no tile divides, and the 16-row and
// 32x64 tiles, through the graph path.
#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_dense_matches_the_stock_kernel() -> Result<()> {
    use crate::{storage::Projection, Device, Linear};
    use Kernel::*;
    let device = Device::Cuda;
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
    let value = |i: usize, seed: usize| match hash(i, seed) % 29 {
        0 => -0.,
        h => (h as f32 - 14.) * 0.173 + (i % 97) as f32 * 1e-3,
    };
    let tiled = &[Prefill, DecodeK, Prefill32x64, Prefill16][..];
    let up = tiled;
    let down = (&[1, 32, 48][..], tiled);
    #[cfg(tensil_p32_down)]
    let capability = super::Context::retain()?.capability()?;
    #[cfg(tensil_sm75_fast)]
    let up = if super::sm75_fast(capability) {
        &[Prefill, Decode1536, Prefill32x64, Prefill16][..]
    } else {
        up
    };
    #[cfg(tensil_p32_down)]
    let down = if super::split_down(capability) {
        // P32 down rounds eight partial sums. sm75_tests checks that order separately.
        (
            &[1, 48, 64][..],
            &[Split, Merge, Prefill, DecodeK, Prefill32x64, Prefill16][..],
        )
    } else {
        down
    };
    for (inputs, outputs, rows, kernels) in [
        (
            96,
            48,
            &[1, 7, 16, 32, 512][..],
            &[Prefill, DecodeK, Prefill16][..],
        ),
        (97, 37, &[1, 7, 16, 33][..], &[Prefill, Decode]),
        (1536, 8960, &[1, 64][..], up),
        (8960, 1536, down.0, down.1),
    ] {
        let data = (0..outputs * inputs)
            .map(|i| (value(i, outputs).to_bits() >> 16) as u16)
            .collect();
        let layer = Linear::dense_bf16([outputs, inputs], data)?;
        let max = *rows.last().unwrap();
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_DENSE.set(stock);
            SELECTED.take();
            let p = Projection::new(device, &layer, max, inputs);
            STOCK_DENSE.set(false);
            let mut p = p?;
            assert_eq!(SELECTED.take(), if stock { &[][..] } else { kernels });
            if !stock {
                // Prepare while the first plan holds the cache entries, then run after it drops.
                p = Projection::new(device, &layer, max, inputs)?;
                assert_eq!(SELECTED.take(), kernels);
            }
            let mut bits = Vec::new();
            for &n in rows {
                let y = p.run(n, if stock { 0xa5 } else { 0x5a }, |i, j| {
                    value(i * inputs + j, 7)
                })?;
                bits.extend(y.iter().map(|v| v.to_bits()));
            }
            runs.push(bits);
        }
        assert!(runs[0] == runs[1], "{inputs}x{outputs}");
    }
    Ok(())
}

// The launches pass these bytes, so each must cover stock's static shared arrays.
#[cfg(test)]
#[test]
fn dense_lowers_with_the_launch_shared_memory() -> Result<()> {
    for (kernel, bytes) in [
        (Kernel::Prefill, 3168),
        (Kernel::Decode, 17028),
        (Kernel::Prefill16, 4224),
        (Kernel::Prefill32x64, 6272),
        (Kernel::DecodeK, 1056),
        #[cfg(tensil_sm75_fast)]
        (Kernel::Decode1536, 32),
        #[cfg(tensil_sm75_fast)]
        (Kernel::Q4, 0),
        #[cfg(tensil_sm75_fast)]
        (Kernel::G4, 21504),
        #[cfg(tensil_p32_down)]
        (Kernel::Split, 13312),
        #[cfg(tensil_p32_down)]
        (Kernel::Merge, 0),
        #[cfg(tensil_sm75_fast)]
        (Kernel::Score128, 16640),
    ] {
        assert_eq!(source(kernel)?.1, bytes, "{kernel:?}");
    }
    Ok(())
}
