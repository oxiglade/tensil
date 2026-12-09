use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// The stock `post_qkv`: the Q, K or V bias, then RoPE on 128-wide heads, whose pairs sit 64 apart, by each
// row's 2x2 rotations, written `shape[1]` floats in for the K/V append. Width 0 adds the 256-wide bias
// alone. Adding each product to 0 turns a -0 product into +0, as stock does.
#[cube(no_debug_symbols)]
fn post_qkv(src: &[f32], dst: &mut [f32], bias: &[f32], rot: &[f32], shape: &[u32]) {
    let i = ABSOLUTE_POS_X;
    let w = shape[0];
    let offset = shape[1];
    if w == 0 {
        dst[(offset + i) as usize] = src[i as usize] + bias[(i % 256) as usize];
    } else {
        let row = i / (w / 2);
        let pair = i % 64;
        let col = (i / 64 % (w / 128)) * 128 + pair;
        let j = row * w + col;
        let a = src[j as usize] + bias[col as usize];
        let b = src[(j + 64) as usize] + bias[(col + 64) as usize];
        let m = row * 256 + pair * 4;
        dst[(offset + j) as usize] =
            (0.0 + rot[m as usize] * a) + (0.0 + rot[(m + 1) as usize] * b);
        dst[(offset + j + 64) as usize] =
            (0.0 + rot[(m + 2) as usize] * a) + (0.0 + rot[(m + 3) as usize] * b);
    }
}

// 256 threads, the most M5 Max's 512-row dispatch puts in one threadgroup.
pub(super) fn source() -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(256).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("post_qkv"),
    );
    let scope = &builder.scope;
    macro_rules! buffer {
        ($ty:ty, $slot:literal) => {
            slice::from_raw_parts::<$ty>(
                scope,
                scope.global($slot, None, <$ty>::__expand_as_type(scope)),
                0usize.into_expand(scope),
                (u32::MAX as usize).into_expand(scope),
            )
        };
    }
    let mut dst = buffer!(f32, 1);
    post_qkv::expand(
        scope,
        &buffer!(f32, 0),
        &mut dst,
        &buffer!(f32, 2),
        &buffer!(f32, 3),
        &buffer!(u32, 4),
    );
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal post_qkv"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal post_qkv source"))
}
