use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;

pub(super) const THREADS: u32 = 128;

#[cube(no_debug_symbols)]
pub(super) fn weight(code: u32, scale: f32) -> f32 {
    let halves = (0xc8643210u32 >> ((code & 7) * 4)) & 15;
    let magnitude = f32::cast_from(halves) * 0.5;
    select(code >= 8, -magnitude, magnitude) * scale
}

#[cube(no_debug_symbols)]
fn mx_raw_row(
    packed: &[u8],
    x: &[f32],
    y: &mut [f32],
    #[comptime] groups: u32,
    #[comptime] outputs: u32,
) {
    let row = ABSOLUTE_POS_X;
    if row < outputs {
        let mut sum = 0.0f32;
        for g in 0..groups {
            let block = row * groups + g;
            let exponent = packed[(outputs * groups * 16 + block) as usize];
            let scale = f32::reinterpret(u32::cast_from(exponent) << 23);
            for j in 0..16u32 {
                let pair = u32::cast_from(packed[(block * 16 + j) as usize]);
                let k = (g * 32 + j * 2) as usize;
                sum += weight(pair & 15, scale) * x[k];
                sum += weight(pair >> 4, scale) * x[k + 1];
            }
        }
        y[row as usize] = sum;
    }
}

pub(super) fn source(groups: u32, outputs: u32) -> Result<CString> {
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(THREADS).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("mx_raw_row"),
    );
    let s = &b.scope;
    let packed = slice::from_raw_parts::<u8>(
        s,
        s.global(0, None, u8::__expand_as_type(s)),
        0usize.into_expand(s),
        ((groups * outputs * 17) as usize).into_expand(s),
    );
    let x = slice::from_raw_parts::<f32>(
        s,
        s.global(1, None, f32::__expand_as_type(s)),
        0usize.into_expand(s),
        ((groups * 32) as usize).into_expand(s),
    );
    let mut y = slice::from_raw_parts::<f32>(
        s,
        s.global(2, None, f32::__expand_as_type(s)),
        0usize.into_expand(s),
        (outputs as usize).into_expand(s),
    );
    mx_raw_row::expand(s, &packed, &x, &mut y, groups, outputs);
    let kernel = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower one-row CUDA MXFP4"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid CUDA MXFP4 source"))
}

#[cfg(test)]
#[test]
fn lowers_to_the_checked_in_source() -> Result<()> {
    for (outputs, text) in [
        (2880, include_str!("../../tests/generated/mx-90-2880.cu")),
        (5760, include_str!("../../tests/generated/mx-90-5760.cu")),
    ] {
        crate::broadcast_binary::assert_source(&source(90, outputs)?, text);
    }
    Ok(())
}
