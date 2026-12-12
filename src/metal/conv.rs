use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// ConvSpec packs stride, leading padding and dilation as little-endian u64 pairs after ten shape words.
#[cube(no_debug_symbols)]
fn param(s: &[u32], #[comptime] at: usize) -> u64 {
    u64::cast_from(s[at]) | (u64::cast_from(s[at + 1]) << 32)
}

#[cube(no_debug_symbols)]
fn conv2d(x: &[f32], w: &[f32], y: &mut [f32], s: &[u32]) {
    let i = ABSOLUTE_POS_X;
    let channels = s[0];
    let height = s[1];
    let width = s[2];
    let outputs = s[3];
    let group_channels = s[4];
    let kh = s[5];
    let kw = s[6];
    let oh = s[7];
    let ow = s[8];
    let groups = s[9];
    let plane = i / ow / oh;
    let o = plane % outputs;
    let c0 = o / (outputs / groups) * group_channels;
    let top = u64::cast_from(i / ow % oh) * param(s, 10usize);
    let left = u64::cast_from(i % ow) * param(s, 12usize);
    let mut sum = 0.0f32;
    for c in 0..group_channels {
        for ky in 0..kh {
            let h = top + u64::cast_from(ky) * param(s, 18usize) - param(s, 14usize);
            if h < u64::cast_from(height) {
                for kx in 0..kw {
                    let col = left + u64::cast_from(kx) * param(s, 20usize) - param(s, 16usize);
                    if col < u64::cast_from(width) {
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

pub(super) fn source() -> Result<CString> {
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
    conv2d::expand(
        scope,
        &buffer!(f32, 0),
        &buffer!(f32, 1),
        &mut y,
        &buffer!(u32, 3),
    );
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal conv2d"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal conv2d source"))
}
