use super::BatchKernel;
use crate::{Error, Result};
use cubecl::ir::FuncOpExt;
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;
use std::sync::{Arc, Mutex, Weak};

// Stock `dense.ptx`: one thread per output of the active prefix, products added in ascending K from +0,
// then the residual and a max against +0 when `fused` is set.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn dense(
    w: &[f32],
    x: &[f32],
    r: &[f32],
    y: &mut [f32],
    inputs: u32,
    outputs: u32,
    count: u32,
    fused: u32,
) {
    let i = CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X;
    if i < count {
        let wb = (i % outputs) as usize * inputs as usize;
        let xb = (i / outputs) as usize * inputs as usize;
        let mut sum = 0.0f32;
        let mut k = 0usize;
        while k < inputs as usize {
            sum += w[wb + k] * x[xb + k];
            k += 1;
        }
        if fused != 0 {
            sum = f32::max(sum + r[i as usize], 0.0f32);
        }
        y[i as usize] = sum;
    }
}

// The text of the stock entry point with stock's eight parameters (w, x, r, y, inputs, outputs, count, fused).
pub(super) fn source() -> Result<CString> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("dense"),
    );
    let s = &b.scope;
    macro_rules! view {
        ($slot:literal) => {
            slice::from_raw_parts::<f32>(
                s,
                s.global($slot, None, f32::__expand_as_type(s)),
                0usize.into_expand(s),
                usize::MAX.into_expand(s),
            )
        };
    }
    let (w, x, r, mut y) = (view!(0), view!(1), view!(2), view!(3));
    macro_rules! arg {
        () => {{
            let id = s
                .state()
                .entry_func
                .push_argument(s.ctx(), u32::__expand_as_type(s));
            s.kernel_arg(id).into()
        }};
    }
    let (inputs, outputs, count, fused): (
        NativeExpand<u32>,
        NativeExpand<u32>,
        NativeExpand<u32>,
        NativeExpand<u32>,
    ) = (arg!(), arg!(), arg!(), arg!());
    dense::expand(s, &w, &x, &r, &mut y, inputs, outputs, count, fused);
    let lowered = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA f32 dense"))?;
    CString::new(lowered.source).map_err(|_| Error::Invalid("invalid CUDA f32 dense source"))
}

#[cfg(test)]
thread_local!(pub(super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

#[cfg(test)]
thread_local!(pub(super) static STOCK_DENSE_F32: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

pub(super) fn stock() -> bool {
    #[cfg(test)]
    return STOCK_DENSE_F32.get();
    #[cfg(not(test))]
    false
}

// One module while any plan holds it; the text depends on nothing.
pub(super) fn load() -> Result<Arc<BatchKernel>> {
    static CACHE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    let mut cached = CACHE.lock().unwrap();
    if let Some(loaded) = cached.upgrade() {
        return Ok(loaded);
    }
    let loaded = super::nvrtc::load(&source()?, c"dense")?;
    *cached = Arc::downgrade(&loaded);
    Ok(loaded)
}

// Generated against stock `dense` in the same process, bit for bit, raw and with a fused residual and ReLU, at
// widths no block divides and row counts past one block, on weights and inputs holding -0 and subnormals. A
// finite pass must give finite raw outputs of both signs and some positive fused ones; a second pass adds
// infinities and NaNs.
#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_f32_dense_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Linear, RowInput};
    let device = Device::Cuda;
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
    let value = |i: usize, seed: usize, finite: bool| match hash(i, seed) % 37 {
        0 => -0.,
        1 => 1e-40,
        2 => -3e-39,
        3 if !finite && seed != 11 => f32::INFINITY,
        4 if !finite && seed != 11 => f32::NAN,
        h => (h as f32 - 18.) * 0.173 + (i % 97) as f32 * 1e-3,
    };
    for (finite, inputs, outputs, rows) in [
        (true, 97, 37, &[1, 7, 130][..]),
        (true, 64, 300, &[1, 3][..]),
        (false, 97, 37, &[1, 7, 130][..]),
        (false, 64, 300, &[1, 3][..]),
    ] {
        let data = (0..outputs * inputs)
            .map(|i| value(i, outputs, finite))
            .collect();
        let layer = Linear::dense([outputs, inputs], data)?;
        let max = *rows.last().unwrap();
        let x = layer.input(1..=max);
        let r = RowInput::matrix(1..=max, layer.widths().1)?;
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_DENSE_F32.set(stock);
            let before = LOWERED.get();
            let plans = device
                .prepare(&layer.forward(&x))
                .and_then(|raw| Ok((raw, device.prepare(layer.forward(&x).add(&r).relu())?)));
            STOCK_DENSE_F32.set(false);
            let (mut raw, mut block) = plans?;
            assert!(stock == (LOWERED.get() == before));
            let mut ib = device.buffer_for(&x)?;
            let mut rb = device.buffer_for(&r)?;
            let mut out = block.output_buffer()?;
            let mut bits = Vec::new();
            for &n in rows {
                let input = ib.fill_rows(..n, |i, row| {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = value(i * inputs + j, 7, finite);
                    }
                })?;
                let residual = rb.fill_rows(..n, |i, row| {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = value(i * outputs + j, 11, finite) * 40.;
                    }
                })?;
                out.storage.poison(if stock { 0xa5 } else { 0x5a })?;
                let y = raw.run_into(x.bind(&input), &mut out)?;
                let y = y.as_flat();
                if finite {
                    assert!(
                        y.iter().all(|v| v.is_finite()),
                        "{inputs}x{outputs} raw finite"
                    );
                    assert!(y.iter().any(|&v| v > 0.) && y.iter().any(|&v| v < 0.));
                }
                bits.extend(y.iter().map(|v| v.to_bits()));
                out.storage.poison(if stock { 0xa5 } else { 0x5a })?;
                let y = block.run_into((r.bind(&residual), x.bind(&input)), &mut out)?;
                let y = y.as_flat();
                assert!(
                    !finite || y.iter().any(|&v| v > 0.),
                    "{inputs}x{outputs} fused positive"
                );
                bits.extend(y.iter().map(|v| v.to_bits()));
            }
            runs.push(bits);
        }
        assert!(runs[0] == runs[1], "{inputs}x{outputs} finite {finite}");
    }
    Ok(())
}
