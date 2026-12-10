use super::BatchKernel;
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::sync::{Arc, Mutex, Weak};

// The stock `causal_softmax`: one block of 256 per row of at most 768, three elements per thread, masked
// past `width - queries + row % queries`, and a halving tree in shared memory for the maximum and the sum.
#[cube(no_debug_symbols)]
fn causal(x: &[f32], y: &mut [f32], width: u32, queries: u32, scale: f32) {
    let lane = UNIT_POS_X;
    let row = CUBE_POS_X;
    let base = row as usize * width as usize;
    let last = width - queries + row % queries;
    let mut s = Shared::<[f32]>::new_slice(256usize);
    let mut a = f32::new(f64::NEG_INFINITY);
    if lane <= last {
        a = x[base + lane as usize] * scale;
    }
    let mut b = f32::new(f64::NEG_INFINITY);
    if lane + 256 <= last {
        b = x[base + lane as usize + 256] * scale;
    }
    let mut c = f32::new(f64::NEG_INFINITY);
    if lane + 512 <= last {
        c = x[base + lane as usize + 512] * scale;
    }
    s[lane as usize] = f32::max(f32::max(a, b), c);
    sync_cube();
    let mut d = 128u32;
    while d > 0 {
        if lane < d {
            s[lane as usize] = f32::max(s[lane as usize], s[(lane + d) as usize]);
        }
        sync_cube();
        d /= 2;
    }
    let maximum = s[0];
    a = f32::exp(a - maximum);
    b = f32::exp(b - maximum);
    c = f32::exp(c - maximum);
    sync_cube();
    s[lane as usize] = (a + b) + c;
    sync_cube();
    let mut d = 128u32;
    while d > 0 {
        if lane < d {
            s[lane as usize] += s[(lane + d) as usize];
        }
        sync_cube();
        d /= 2;
    }
    if lane < width {
        y[base + lane as usize] = a / s[0];
    }
    if lane + 256 < width {
        y[base + lane as usize + 256] = b / s[0];
    }
    if lane + 512 < width {
        y[base + lane as usize + 512] = c / s[0];
    }
}

// Stock's five parameters (x, y, width, queries, scale) and the dynamic shared memory bytes the launch
// must pass.
pub(super) fn source() -> Result<(std::ffi::CString, u32)> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(256).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("causal_softmax"),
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
    let (x, mut y) = (view!(f32, 0), view!(f32, 1));
    use cubecl::ir::FuncOpExt;
    macro_rules! arg {
        ($ty:ty) => {{
            let id = s
                .state()
                .entry_func
                .push_argument(s.ctx(), <$ty>::__expand_as_type(s));
            s.kernel_arg(id).into()
        }};
    }
    let (width, queries, scale): (NativeExpand<u32>, NativeExpand<u32>, NativeExpand<f32>) =
        (arg!(u32), arg!(u32), arg!(f32));
    causal::expand(s, &x, &mut y, width, queries, scale);
    let lowered = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA softmax"))?;
    let shared = lowered.shared_memory_size as u32;
    let source = std::ffi::CString::new(lowered.source)
        .map_err(|_| Error::Invalid("invalid CUDA softmax source"))?;
    Ok((source, shared))
}

#[cfg(test)]
thread_local!(pub(super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

#[cfg(test)]
thread_local!(pub(super) static STOCK_SOFTMAX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

pub(super) fn stock() -> bool {
    #[cfg(test)]
    return STOCK_SOFTMAX.get();
    #[cfg(not(test))]
    false
}

// One module while any plan holds it; the text depends on nothing.
pub(super) fn load() -> Result<(Arc<BatchKernel>, u32)> {
    static CACHE: Mutex<(Weak<BatchKernel>, u32)> = Mutex::new((Weak::new(), 0));
    let mut cached = CACHE.lock().unwrap();
    if let Some(loaded) = cached.0.upgrade() {
        return Ok((loaded, cached.1));
    }
    let (text, shared) = source()?;
    let loaded = super::nvrtc::load(&text, c"causal_softmax")?;
    *cached = (Arc::downgrade(&loaded), shared);
    Ok((loaded, shared))
}

#[cfg(test)]
#[test]
fn softmax_lowers_with_the_stock_shared_memory() -> Result<()> {
    assert_eq!(source()?.1, 1024);
    Ok(())
}

// Scaled, masked causal softmax over up to 700 keys, generated against stock `causal_softmax` in the same
// process, bit for bit: one, two and three elements per thread, ties, infinities and a NaN.
#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_softmax_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let device = Device::Cuda;
    let mut ws = device.workspace()?;
    let query = Input::new((Dim::dynamic(1..=4)?, 1, 2, 8))?;
    let key = Input::new((Dim::dynamic(1..=700)?, 1, 1, 8))?;
    let qt = Tensor::input(&query).permute([1, 2, 0, 3])?;
    let kt = Tensor::input(&key).permute([1, 2, 3, 0])?;
    let p = (&qt.matmul(&kt)? * 0.37).mask_causal()?.softmax(3)?;
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
    let (mut qb, mut kb) = (query.reserve(device)?, key.reserve(device)?);
    let mut runs = Vec::new();
    for stock in [true, false] {
        STOCK_SOFTMAX.set(stock);
        let before = LOWERED.get();
        let mut outputs = Outputs::new();
        let y = outputs.request(&p);
        let plan = outputs.prepare(&mut ws);
        STOCK_SOFTMAX.set(false);
        let plan = plan?;
        assert_eq!(LOWERED.get() - before, u32::from(!stock));
        let mut out = y.reserve(device)?;
        let mut bits = Vec::new();
        for (rows, keys, special) in [
            (1, 1, 0.),
            (4, 255, 0.),
            (3, 256, 0.),
            (4, 511, f32::INFINITY),
            (2, 513, f32::NAN),
            (4, 700, 0.),
            (1, 700, -f32::INFINITY),
        ] {
            qb.fill([rows, 1, 2, 8], |i| (hash(i, 1) % 13) as f32 * 0.5 - 3.)?;
            kb.fill([keys, 1, 1, 8], |i| {
                if i == 8 * (keys / 2) {
                    special
                } else {
                    (hash(i, 2) % 9) as f32 * 0.25 - 1.
                }
            })?;
            out.poison(if stock { 0xa5 } else { 0x5a })?;
            plan.run(
                &mut ws,
                [query.bind(&qb), key.bind(&kb)],
                [y.bind(&mut out)],
            )?;
            bits.extend(out.read()?.iter().map(|v| v.to_bits()));
        }
        runs.push(bits);
    }
    assert!(runs[0] == runs[1]);
    Ok(())
}
