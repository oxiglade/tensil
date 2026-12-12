use super::BatchKernel;
use crate::{Error, Result};
use cubecl_core::{self as cubecl, ir::FuncOpExt, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;
use std::sync::{Arc, Mutex, Weak};

// Must match ConvSpec passed by value at launch.
#[derive(CubeType, Clone, Copy)]
#[repr(C)]
struct Dims {
    channels: u32,
    height: u32,
    width: u32,
    outputs: u32,
    group_channels: u32,
    kh: u32,
    kw: u32,
    oh: u32,
    ow: u32,
    groups: u32,
    stride_h: u64,
    stride_w: u64,
    pad_h: u64,
    pad_w: u64,
    dilation_h: u64,
    dilation_w: u64,
}

#[cube(no_debug_symbols)]
fn conv2d(x: &[f32], w: &[f32], y: &mut [f32], s: Dims, count: u32) {
    let i = ABSOLUTE_POS_X;
    if i >= count {
        terminate!();
    }
    let plane = i / s.ow / s.oh;
    let o = plane % s.outputs;
    let c0 = o / (s.outputs / s.groups) * s.group_channels;
    let top = u64::cast_from(i / s.ow % s.oh) * s.stride_h;
    let left = u64::cast_from(i % s.ow) * s.stride_w;
    let mut sum = 0.0f32;
    for c in 0..s.group_channels {
        for ky in 0..s.kh {
            let h = top + u64::cast_from(ky) * s.dilation_h - s.pad_h;
            if h < u64::cast_from(s.height) {
                for kx in 0..s.kw {
                    let col = left + u64::cast_from(kx) * s.dilation_w - s.pad_w;
                    if col < u64::cast_from(s.width) {
                        let a = ((plane / s.outputs * s.channels + c0 + c) * s.height
                            + u32::cast_from(h))
                            * s.width
                            + u32::cast_from(col);
                        let b = ((o * s.group_channels + c) * s.kh + ky) * s.kw + kx;
                        sum += x[a as usize] * w[b as usize];
                    }
                }
            }
        }
    }
    y[i as usize] = sum;
}

fn source() -> Result<CString> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("conv2d"),
    );
    let s = &builder.scope;
    let buffer = |slot| {
        slice::from_raw_parts::<f32>(
            s,
            s.global(slot, None, f32::__expand_as_type(s)),
            0usize.into_expand(s),
            usize::MAX.into_expand(s),
        )
    };
    let (x, w, mut y) = (buffer(0), buffer(1), buffer(2));
    let ty = Dims::__expand_as_type(s);
    let dims = s.state().entry_func.push_argument(s.ctx(), ty);
    let local = s.create_local_mut(ty, None);
    s.register(&cubecl::ir::dialect::memory::StoreOp::new(
        s.ctx_mut(),
        local,
        s.kernel_arg(dims),
    ));
    let dims = <Dims as HostShareable>::__expand_runtime_place(s, local.into());
    let count = s
        .state()
        .entry_func
        .push_argument(s.ctx(), u32::__expand_as_type(s));
    conv2d::expand(s, &x, &w, &mut y, dims, s.kernel_arg(count).into());
    let kernel = CppCompiler::<Cuda>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA conv2d"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid CUDA conv2d source"))
}

#[cfg(test)]
thread_local! {
    static STOCK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SELECTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(super) fn stock() -> bool {
    #[cfg(test)]
    return STOCK.get();
    #[cfg(not(test))]
    false
}

pub(super) fn load() -> Result<Arc<BatchKernel>> {
    static CACHE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    #[cfg(test)]
    SELECTED.set(true);
    BatchKernel::get_or_load(&CACHE, || super::nvrtc::load(&source()?, c"conv2d"))
}

#[cfg(test)]
#[test]
fn generated_conv2d_takes_stock_parameters() -> Result<()> {
    use crate::conv::ConvSpec;
    use std::mem::{offset_of, size_of};
    assert_eq!(size_of::<ConvSpec>(), 88);
    assert_eq!(offset_of!(ConvSpec, stride), 40);
    assert_eq!(offset_of!(ConvSpec, padding), 56);
    assert_eq!(offset_of!(ConvSpec, dilation), 72);
    let src = source()?;
    let src = src.to_str().unwrap();
    let (name, body) = src
        .split_once("struct alignas(8) ")
        .unwrap()
        .1
        .split_once(" {")
        .unwrap();
    let mut fields = body.trim_start().lines();
    for i in 0..16 {
        let bits = if i < 10 { 32 } else { 64 };
        assert_eq!(fields.next().unwrap(), format!("uint{bits}_t _{i};"));
    }
    assert_eq!(fields.next(), Some("};"));
    let mut args = src
        .split_once(" conv2d(")
        .unwrap()
        .1
        .split_once(')')
        .unwrap()
        .0
        .split(", ");
    for ty in ["float const*", "float const*", "float *"] {
        assert!(args.next().unwrap().starts_with(ty));
    }
    assert!(args.next().unwrap().starts_with(&format!("{name} const v")));
    assert!(args.next().unwrap().starts_with("uint32_t const v"));
    assert!(args.next().is_none());
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_conv2d_matches_the_stock_kernel() -> Result<()> {
    use crate::{Conv2d, Device, Input, Outputs, Tensor};
    let device = Device::Cuda;
    let mut ws = device.workspace()?;
    let wide = 1usize << 32;
    let base = Conv2d {
        stride: [1, 2],
        padding: [[2, 2], [1, 0]],
        dilation: [2, 1],
        groups: 2,
    };
    let mut check = |input: [usize; 4], filter: [usize; 4], cases: &[Conv2d]| -> Result<()> {
        let x = Input::new(input)?;
        let w = Input::new(filter)?;
        let mut xb = x.reserve(device)?;
        let mut wb = w.reserve(device)?;
        xb.fill(input, |i| (i % 37) as f32 / 7. - 2.)?;
        wb.fill(filter, |i| (i % 17) as f32 / 3. - 3.)?;
        for &params in cases {
            let y = Tensor::input(&x).conv2d(&Tensor::input(&w), params)?;
            let mut run = |stock| -> Result<Vec<u32>> {
                let mut outputs = Outputs::new();
                let out = outputs.request(&y);
                STOCK.set(stock);
                SELECTED.set(false);
                let plan = outputs.prepare(&mut ws);
                STOCK.set(false);
                let plan = plan?;
                assert_eq!(SELECTED.get(), !stock);
                let mut dst = out.reserve(device)?;
                let poison = if stock { 0x55 } else { 0xaa };
                dst.poison(poison)?;
                let before = LOWERED.get();
                plan.run(&mut ws, [x.bind(&xb), w.bind(&wb)], [out.bind(&mut dst)])?;
                assert_eq!(LOWERED.get(), before);
                let values = dst.read()?;
                assert!(values
                    .iter()
                    .all(|v| v.to_bits() != u32::from_ne_bytes([poison; 4])));
                assert!(values.iter().all(|v| v.is_finite()));
                assert!(values.iter().any(|&v| v != 0.0));
                Ok(values.iter().map(|v| v.to_bits()).collect())
            };
            assert_eq!(run(true)?, run(false)?);
        }
        Ok(())
    };
    check(
        [2, 6, 7, 9],
        [4, 3, 3, 2],
        &[
            base,
            Conv2d {
                padding: [[wide + 2; 2], [1, 0]],
                dilation: [wide + 2, 1],
                ..base
            },
            Conv2d {
                stride: [wide + 1, wide / 2],
                padding: [[wide + 1; 2], [wide; 2]],
                ..base
            },
            Conv2d {
                stride: [1, 1],
                padding: [[2; 2], [wide + 3, 0]],
                dilation: [2, wide + 3],
                ..base
            },
            Conv2d {
                stride: [1, wide + 2],
                padding: [[2; 2], [wide + 1, wide]],
                ..base
            },
        ],
    )?;
    check(
        [1, 8, 10, 11],
        [6, 4, 3, 5],
        &[Conv2d {
            stride: [2, 1],
            padding: [[0, 1], [3, 2]],
            dilation: [1, 2],
            groups: 2,
        }],
    )
}
