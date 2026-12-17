use crate::{conv::ConvSpec, Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// One kernel per prepared ConvSpec: every shape word is a literal, so the divisions, bounds and tap
// offsets fold, and no parameter is read from memory. Taps keep the stock channel, row, column order.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn conv2d(
    x: &[f32],
    w: &[f32],
    y: &mut [f32],
    #[comptime] input: [u32; 3],
    #[comptime] filter: [u32; 4],
    #[comptime] output: [u32; 2],
    #[comptime] groups: u32,
    #[comptime] params: [u64; 6],
    #[comptime] unroll: bool,
) {
    let channels = comptime![input[0]];
    let height = comptime![input[1]];
    let width = comptime![input[2]];
    let outputs = comptime![filter[0]];
    let group_channels = comptime![filter[1]];
    let kh = comptime![filter[2]];
    let kw = comptime![filter[3]];
    let oh = comptime![output[0]];
    let ow = comptime![output[1]];
    let stride_h = comptime![params[0]];
    let stride_w = comptime![params[1]];
    let pad_h = comptime![params[2]];
    let pad_w = comptime![params[3]];
    let dil_h = comptime![params[4]];
    let dil_w = comptime![params[5]];
    let i = ABSOLUTE_POS_X;
    let plane = i / ow / oh;
    let o = plane % outputs;
    let c0 = o / comptime![outputs / groups] * group_channels;
    let top = u64::cast_from(i / ow % oh) * stride_h;
    let left = u64::cast_from(i % ow) * stride_w;
    let mut sum = 0.0f32;
    for c in 0..group_channels {
        #[unroll(unroll)]
        for ky in 0..kh {
            let h = top + u64::cast_from(ky) * dil_h - pad_h;
            if h < comptime![height as u64] {
                #[unroll(unroll)]
                for kx in 0..kw {
                    let col = left + u64::cast_from(kx) * dil_w - pad_w;
                    if col < comptime![width as u64] {
                        let a = ((plane / outputs * channels + c0 + c) * height
                            + u32::cast_from(h))
                            * width
                            + u32::cast_from(col);
                        let b = ((o * group_channels + c) * kh + ky) * kw + kx;
                        sum += x[a as usize] * w[b as usize];
                    }
                }
            }
        }
    }
    y[i as usize] = sum;
}

pub(super) fn source(spec: &ConvSpec) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("conv2d"),
    );
    let scope = &builder.scope;
    macro_rules! buffer {
        ($ty:ty, $slot:literal) => {
            slice::from_raw_parts::<$ty>(
                scope,
                scope.global($slot, None, <$ty>::__expand_as_type(scope)),
                0usize.into_expand(scope),
                usize::MAX.into_expand(scope),
            )
        };
    }
    let mut y = buffer!(f32, 2);
    let [sh, sw] = spec.stride;
    let [ph, pw] = spec.padding;
    let [dh, dw] = spec.dilation;
    conv2d::expand(
        scope,
        &buffer!(f32, 0),
        &buffer!(f32, 1),
        &mut y,
        spec.input,
        spec.filter,
        spec.output,
        spec.groups,
        [sh, sw, ph, pw, dh, dw],
        spec.filter[2] * spec.filter[3] <= 25,
    );
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal conv2d"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal conv2d source"))
}
