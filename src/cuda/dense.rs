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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kernel {
    Prefill,
    Decode,
    Prefill16,
    Prefill32x64,
    DecodeK,
}

impl Kernel {
    pub(super) fn entry(self) -> &'static std::ffi::CStr {
        match self {
            Kernel::Prefill => c"dense_prefill",
            Kernel::Decode => c"dense_decode",
            Kernel::Prefill16 => c"dense_prefill16",
            Kernel::Prefill32x64 => c"prefill32x64",
            Kernel::DecodeK => c"dense_decode_k",
        }
    }
}

// The text of one stock entry point, with stock's eight parameters (w, x, r, y, k, c, count, flags), and its
// dynamic shared memory bytes, which the launch must pass.
pub(super) fn source(kernel: Kernel) -> Result<(CString, u32)> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(if kernel == Kernel::DecodeK { 256 } else { 128 }).into(),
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
thread_local!(pub(super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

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
    static CACHE: [Mutex<(Weak<BatchKernel>, u32)>; 5] =
        [const { Mutex::new((Weak::new(), 0)) }; 5];
    let mut cached = CACHE[kernel as usize].lock().unwrap();
    if let Some(loaded) = cached.0.upgrade() {
        return Ok((loaded, cached.1));
    }
    let (text, shared) = source(kernel)?;
    let loaded = super::nvrtc::load(&text, kernel.entry())?;
    *cached = (Arc::downgrade(&loaded), shared);
    Ok((loaded, shared))
}

// Generated against stock `bf16.cu` in the same process, bit for bit, through every generated entry point:
// decode at odd K and decode_k at even K (96, 1536 and 8960, whose 4480 pairs leave half the threads one
// pair short), the 8x16 prefill on rows no tile divides, the 16-row and
// 32x64 tiles, and a residual.
#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_dense_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Linear, RowInput};
    let device = Device::Cuda;
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
    let value = |i: usize, seed: usize| match hash(i, seed) % 29 {
        0 => -0.,
        h => (h as f32 - 14.) * 0.173 + (i % 97) as f32 * 1e-3,
    };
    // (inputs, outputs, rows, kernels lowered by the generated plans)
    for (inputs, outputs, rows, kernels) in [
        (96, 48, &[1, 7, 16, 32, 512][..], 3),
        (97, 37, &[1, 7, 16, 33][..], 2),
        (1536, 8960, &[1, 64][..], 4),
        (8960, 1536, &[1, 32, 48][..], 4),
    ] {
        let data = (0..outputs * inputs)
            .map(|i| (value(i, outputs).to_bits() >> 16) as u16)
            .collect();
        let layer = Linear::dense_bf16([outputs, inputs], data)?;
        let max = *rows.last().unwrap();
        let x = layer.input(1..=max);
        let r = RowInput::matrix(1..=max, layer.widths().1)?;
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_DENSE.set(stock);
            let before = LOWERED.get();
            let plans = device
                .prepare(&layer.forward(&x))
                .and_then(|raw| Ok((raw, device.prepare(layer.forward(&x).add(&r).relu())?)));
            STOCK_DENSE.set(false);
            let (mut raw, mut block) = plans?;
            assert_eq!(LOWERED.get() - before, if stock { 0 } else { kernels });
            let mut ib = device.buffer_for(&x)?;
            let mut rb = device.buffer_for(&r)?;
            let mut out = block.output_buffer()?;
            let mut bits = Vec::new();
            for &n in rows {
                let input = ib.fill_rows(..n, |i, row| {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = value(i * inputs + j, 7);
                    }
                })?;
                let residual = rb.fill_rows(..n, |i, row| {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = value(i * outputs + j, 11);
                    }
                })?;
                out.storage.poison(if stock { 0xa5 } else { 0x5a })?;
                let y = raw.run_into(x.bind(&input), &mut out)?;
                bits.extend(y.as_flat().iter().map(|v| v.to_bits()));
                out.storage.poison(if stock { 0xa5 } else { 0x5a })?;
                let y = block.run_into((r.bind(&residual), x.bind(&input)), &mut out)?;
                bits.extend(y.as_flat().iter().map(|v| v.to_bits()));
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
    ] {
        assert_eq!(source(kernel)?.1, bytes, "{kernel:?}");
    }
    Ok(())
}
