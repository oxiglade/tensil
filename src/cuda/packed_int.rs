use super::BatchKernel;
use crate::{Error, Result};
use cubecl::ir::types::{PointerType, RuntimeArrayType};
use cubecl::ir::{AddressSpace, FuncOpExt};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;
use std::sync::{Arc, Mutex, Weak};

// Stock `packed_int.ptx`: one thread per output of the active prefix. FP32 row scales precede the byte-aligned
// rows of `bits`-wide two's-complement codes (flags >> 1), code k at bit k * bits, least-significant first. Each
// weight is the code times its row's scale; products are added in ascending K from +0, then the residual and a max
// against +0 when bit 0 is set. INT4 reads one byte per pair of codes, as stock does.
#[cube(no_debug_symbols)]
fn decode(window: u32, shift: u32, bits: u32, scale: f32) -> f32 {
    let top = 32 - bits;
    f32::cast_from(i32::reinterpret((window >> shift) << top) >> i32::cast_from(top)) * scale
}

#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn packed_int(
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
        let bits = flags >> 1;
        let channel = i % outputs;
        let scale = table[channel as usize];
        let stride = (inputs as usize * bits as usize + 7) >> 3;
        let mut c = 4 * outputs as usize + channel as usize * stride;
        let mut k = (i / outputs) as usize * inputs as usize;
        let mut sum = 0.0f32;
        let mut shift = 0u32;
        let mut done = 0u32;
        if bits == 4 {
            let mut p = 0u32;
            while p < inputs >> 1 {
                let pair = u32::cast_from(w[c]);
                sum += decode(pair, 0, 4, scale) * x[k];
                sum += decode(pair, 4, 4, scale) * x[k + 1];
                k += 2;
                c += 1;
                p += 1;
            }
            done = inputs & 0xfffffffeu32;
        }
        while done < inputs {
            let end = shift + bits;
            let mut window = u32::cast_from(w[c]);
            // A crossing code needs a second byte, which is inside this row by construction.
            if end > 8 {
                window |= u32::cast_from(w[c + 1]) << 8;
            }
            sum += decode(window, shift, bits, scale) * x[k];
            c += (end >> 3) as usize;
            shift = end & 7;
            k += 1;
            done += 1;
        }
        if flags & 1 != 0 {
            sum = f32::max(sum + r[i as usize], 0.0f32);
        }
        y[i as usize] = sum;
    }
}

// The text of the stock entry point with stock's eight parameters (weights, input, residual, output, inputs,
// outputs, count, flags). The row scales are the weights binding read as FP32.
pub(super) fn source() -> Result<CString> {
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("packed_int"),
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
    packed_int::expand(s, &w, &table, &x, &r, &mut y, inputs, outputs, count, flags);
    let lowered = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA packed_int"))?;
    CString::new(lowered.source).map_err(|_| Error::Invalid("invalid CUDA packed_int source"))
}

// Plans on this thread pointed at the generated function; a cached module needs no new lowering.
#[cfg(test)]
thread_local!(static SELECTED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

#[cfg(test)]
thread_local!(pub(super) static STOCK_PACKED_INT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

pub(super) fn stock() -> bool {
    #[cfg(test)]
    return STOCK_PACKED_INT.get();
    #[cfg(not(test))]
    false
}

// Points `plan` at the generated function and keeps its module alive with the plan.
pub(super) fn select(plan: &mut super::Plan) -> Result<()> {
    let loaded = load()?;
    plan.kernel = loaded.function;
    #[cfg(test)]
    SELECTED.set(SELECTED.get() + 1);
    plan.dense.push(loaded);
    Ok(())
}

// One module while any plan holds it; the text depends on nothing.
fn load() -> Result<Arc<BatchKernel>> {
    static CACHE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    let mut cached = CACHE.lock().unwrap();
    if let Some(loaded) = cached.upgrade() {
        return Ok(loaded);
    }
    let loaded = super::nvrtc::load(&source()?, c"packed_int")?;
    *cached = Arc::downgrade(&loaded);
    Ok(loaded)
}

// Generated against stock `packed_int` in the same process, bit for bit, at every width from 2 to 8 bits, raw and
// with a fused residual and ReLU, at an odd width no block divides (so INT4's tail code runs), at an even width with
// more than 256 outputs, and at row counts past one block. Codes cover every bit pattern, the most negative code
// included; scales include the smallest normal and subnormal FP32. Inputs hold -0 and subnormals, and a second pass
// adds infinities and NaNs.
#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_packed_int_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Linear, PackedInt, RowInput};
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
    for bits in 2..=8u8 {
        for (finite, inputs, outputs, rows) in [
            (true, 97, 37, &[1, 7, 130][..]),
            (true, 64, 300, &[1, 3][..]),
            (false, 64, 300, &[1, 3][..]),
        ] {
            let stride = (inputs * bits as usize).div_ceil(8);
            let codes = (0..outputs * stride)
                .map(|i| hash(i, 3 + bits as usize) as u8)
                .collect();
            let scales = (0..outputs)
                .map(|o| {
                    [f32::MIN_POSITIVE, 1e-40, 0.37, 3e5][o % 4] * (1. + (o % 7) as f32 * 0.125)
                })
                .collect();
            let layer = Linear::from(PackedInt::from_parts(
                [outputs, inputs],
                bits,
                codes,
                scales,
            )?);
            let max = *rows.last().unwrap();
            let x = layer.input(1..=max);
            let r = RowInput::matrix(1..=max, layer.widths().1)?;
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_PACKED_INT.set(stock);
                let before = SELECTED.get();
                let plans = device
                    .prepare(&layer.forward(&x))
                    .and_then(|raw| Ok((raw, device.prepare(layer.forward(&x).add(&r).relu())?)));
                STOCK_PACKED_INT.set(false);
                let (mut raw, mut block) = plans?;
                assert_eq!(SELECTED.get() - before, if stock { 0 } else { 2 });
                let mut ib = device.buffer_for(&x)?;
                let mut rb = device.buffer_for(&r)?;
                let mut out = block.output_buffer()?;
                let mut bits_out = Vec::new();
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
                    bits_out.extend(y.iter().map(|v| v.to_bits()));
                    out.storage.poison(if stock { 0xa5 } else { 0x5a })?;
                    let y = block.run_into((r.bind(&residual), x.bind(&input)), &mut out)?;
                    let y = y.as_flat();
                    assert!(!finite || y.iter().any(|&v| v > 0.));
                    bits_out.extend(y.iter().map(|v| v.to_bits()));
                }
                runs.push(bits_out);
            }
            assert!(
                runs[0] == runs[1],
                "{bits} bits {inputs}x{outputs} finite {finite}"
            );
        }
    }
    Ok(())
}

// The generated text lowers, so CI sees a lowering failure before a device does.
#[cfg(test)]
#[test]
fn generated_packed_int_lowers() -> Result<()> {
    source().map(drop)
}
