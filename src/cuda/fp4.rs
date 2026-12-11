use super::mx::weight;
use super::BatchKernel;
use crate::{Error, Result};
use cubecl::ir::types::{PointerType, RuntimeArrayType};
use cubecl::ir::{AddressSpace, FuncOpExt};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;
use std::sync::{Arc, Mutex, Weak};

// Stock `fp4.ptx`: one thread per output of the active prefix. Codes for all channels precede their scale bytes;
// NV (flags bit 1) puts 128 FP32 scales before both and groups 16 inputs, MX takes 2^(e-127) per 32, with e = 0
// giving +0. Products are added in ascending K from +0, then the residual and a max against +0 when bit 0 is set.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn fp4(
    w: &[u8],
    table: &[f32],
    x: &[f32],
    r: &[f32],
    y: &mut [f32],
    inputs: u32,
    outputs: u32,
    count: u32,
    flags: u32,
) {
    let i = CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X;
    if i < count {
        let nv = flags & 2 != 0;
        let base = if nv { 512usize } else { 0usize };
        let block_bytes = if nv { 8u32 } else { 16u32 };
        let stride = (inputs >> 1) as usize;
        let groups = inputs >> if nv { 4u32 } else { 5u32 };
        let channel = (i % outputs) as usize;
        let mut s = base + outputs as usize * stride + channel * groups as usize;
        let mut c = base + channel * stride;
        let mut k = (i / outputs) as usize * inputs as usize;
        let mut sum = 0.0f32;
        let mut g = 0u32;
        while g < groups {
            let e = u32::cast_from(w[s]);
            let scale = if nv {
                table[e as usize]
            } else {
                f32::reinterpret(e << 23)
            };
            let mut j = 0u32;
            while j < block_bytes {
                let pair = u32::cast_from(w[c]);
                sum += weight(pair & 15, scale) * x[k];
                sum += weight(pair >> 4, scale) * x[k + 1];
                k += 2;
                c += 1;
                j += 1;
            }
            s += 1;
            g += 1;
        }
        if flags & 1 != 0 {
            sum = f32::max(sum + r[i as usize], 0.0f32);
        }
        y[i as usize] = sum;
    }
}

// The text of the stock entry point with stock's eight parameters (weights, input, residual, output, inputs,
// outputs, count, flags). The NV scale table is the weights binding read as FP32.
pub(super) fn source() -> Result<CString> {
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("fp4"),
    );
    let s = &b.scope;
    macro_rules! view {
        ($ty:ty, $ptr:expr) => {
            slice::from_raw_parts::<$ty>(s, $ptr, 0usize.into_expand(s), usize::MAX.into_expand(s))
        };
    }
    let raw = s.global(0, None, u8::__expand_as_type(s));
    let table = {
        let ctx = s.ctx_mut();
        let array = RuntimeArrayType::get(ctx, f32::__expand_as_type(s));
        let ptr = PointerType::get(ctx, array.into(), AddressSpace::Global(0));
        reinterpret_value(s, raw, ptr.to_handle())
    };
    let (w, table) = (view!(u8, raw), view!(f32, table));
    let x = view!(f32, s.global(1, None, f32::__expand_as_type(s)));
    let r = view!(f32, s.global(2, None, f32::__expand_as_type(s)));
    let mut y = view!(f32, s.global(3, None, f32::__expand_as_type(s)));
    let [inputs, outputs, count, flags] = [(); 4].map(|_| {
        let id = s
            .state()
            .entry_func
            .push_argument(s.ctx(), u32::__expand_as_type(s));
        NativeExpand::<u32>::from(s.kernel_arg(id))
    });
    fp4::expand(s, &w, &table, &x, &r, &mut y, inputs, outputs, count, flags);
    let lowered = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA fp4"))?;
    CString::new(lowered.source).map_err(|_| Error::Invalid("invalid CUDA fp4 source"))
}

// Generated fp4 plans prepared on this thread; a cached module needs no new lowering.
#[cfg(test)]
thread_local!(static SELECTED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

#[cfg(test)]
thread_local!(pub(super) static STOCK_FP4: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

pub(super) fn stock() -> bool {
    #[cfg(test)]
    return STOCK_FP4.get();
    #[cfg(not(test))]
    false
}

// One module while any plan holds it; the text depends on nothing.
pub(super) fn load() -> Result<Arc<BatchKernel>> {
    #[cfg(test)]
    SELECTED.set(SELECTED.get() + 1);
    static CACHE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    let mut cached = CACHE.lock().unwrap();
    if let Some(loaded) = cached.upgrade() {
        return Ok(loaded);
    }
    let loaded = super::nvrtc::load(&source()?, c"fp4")?;
    *cached = Arc::downgrade(&loaded);
    Ok(loaded)
}

// Generated against stock `fp4` in the same process, bit for bit, for MX and NV weights, raw and with a fused
// residual and ReLU, at widths no block divides, with more than 256 outputs in both passes, and row counts past one
// block. Codes cover every nibble; scales include MX 2 and 252, the uploader's limits, and NV 0 and 0x7e. Inputs hold
// -0 and subnormals, and a second pass adds infinities and NaNs.
#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_fp4_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Linear, MxFp4, NvFp4, RowInput};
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
    for (nv, finite, inputs, outputs, rows) in [
        (false, true, 96, 37, &[1, 7, 130][..]),
        (false, true, 64, 300, &[1, 3][..]),
        (false, false, 64, 300, &[1, 3][..]),
        (true, true, 96, 37, &[1, 7, 130][..]),
        (true, true, 48, 300, &[1, 3][..]),
        (true, false, 48, 300, &[1, 3][..]),
    ] {
        let codes = (0..outputs * inputs / 2)
            .map(|i| hash(i, 3) as u8)
            .collect();
        let layer = if nv {
            let scales = (0..outputs * inputs / 16)
                .map(|i| [0, 0x7e, 0x38, 1, (hash(i, 5) % 0x7f) as u8][i % 5])
                .collect();
            Linear::from(NvFp4::from_parts([outputs, inputs], codes, scales, 0.37)?)
        } else {
            let scales = (0..outputs * inputs / 32)
                .map(|i| [2, 252, 127, 3, 120 + (hash(i, 5) % 14) as u8][i % 5])
                .collect();
            Linear::from(MxFp4::from_parts([outputs, inputs], codes, scales)?)
        };
        let max = *rows.last().unwrap();
        let x = layer.input(1..=max);
        let r = RowInput::matrix(1..=max, layer.widths().1)?;
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_FP4.set(stock);
            let before = SELECTED.get();
            let plans = device
                .prepare(&layer.forward(&x))
                .and_then(|raw| Ok((raw, device.prepare(layer.forward(&x).add(&r).relu())?)));
            STOCK_FP4.set(false);
            let (mut raw, mut block) = plans?;
            assert_eq!(SELECTED.get() - before, if stock { 0 } else { 2 });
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
                    assert!(y.iter().any(|&v| v > 0.) && y.iter().any(|&v| v < 0.));
                }
                bits.extend(y.iter().map(|v| v.to_bits()));
                out.storage.poison(if stock { 0xa5 } else { 0x5a })?;
                let y = block.run_into((r.bind(&residual), x.bind(&input)), &mut out)?;
                let y = y.as_flat();
                assert!(!finite || y.iter().any(|&v| v > 0.));
                bits.extend(y.iter().map(|v| v.to_bits()));
            }
            runs.push(bits);
        }
        assert!(
            runs[0] == runs[1],
            "nv {nv} {inputs}x{outputs} finite {finite}"
        );
    }
    Ok(())
}

// The generated text lowers, so CI sees a lowering failure before a device does.
#[cfg(test)]
#[test]
fn generated_fp4_lowers() -> Result<()> {
    source().map(drop)
}
