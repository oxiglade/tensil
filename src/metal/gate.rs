use super::fp::{exp_tail, multiply};
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

#[cube(no_debug_symbols)]
pub(super) fn sigmoid(x: f32) -> f32 {
    if x < -80.0f32 {
        exp_tail(x, 1.0f32)
    } else {
        let e = f32::exp(-f32::abs(x));
        select(x < 0.0f32, e, 1.0f32) / (1.0f32 + e)
    }
}

#[cube(no_debug_symbols)]
pub(super) fn gated(x: f32, t: f32) -> f32 {
    if t < -80.0f32 && !(x.is_nan() || x.is_inf()) {
        exp_tail(t, x)
    } else {
        x * sigmoid(t)
    }
}

// The stock `gate_up_direct`: SiLU of the gate half of `joined` times its up half, d[0] wide.
#[cube(no_debug_symbols)]
fn gate_up(joined: &[f32], dst: &mut [f32], d: &[u32]) {
    let i = ABSOLUTE_POS_X as usize;
    let g = joined[i];
    dst[i] = multiply(gated(g, g), joined[d[0] as usize + i]);
}

// The stock `gate_up_prefill`: SiLU of each gate value times its up value.
#[cube(no_debug_symbols)]
fn gate_up_split(gate: &[f32], up: &[f32], dst: &mut [f32]) {
    let i = ABSOLUTE_POS_X as usize;
    let g = gate[i];
    dst[i] = multiply(gated(g, g), up[i]);
}

// `gate_up_direct`, or with `split` `gate_up_prefill`.
pub(super) fn source(split: bool) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(if split { 256 } else { 32 }).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(if split {
            "gate_up_prefill"
        } else {
            "gate_up_direct"
        }),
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
    if split {
        let mut dst = buffer!(f32, 2);
        gate_up_split::expand(scope, &buffer!(f32, 0), &buffer!(f32, 1), &mut dst);
    } else {
        let mut dst = buffer!(f32, 1);
        gate_up::expand(scope, &buffer!(f32, 0), &mut dst, &buffer!(u32, 2));
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal gate and up"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal gate and up source"))
}
