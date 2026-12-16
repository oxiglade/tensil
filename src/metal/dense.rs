use crate::{Error, Result};
use cubecl_core::{
    self as cubecl,
    ir::{attributes::FuncInterface, FuncOpExt},
    prelude::*,
    Compiler,
};
use cubecl_cpp::{
    metal::{signature::ATTR_BUILTIN_ATTRIBUTE, BuiltInAttr},
    shared::CppCompiler,
    target::Metal,
};
use std::ffi::CString;

type Quad = Vector<f32, Const<4>>;
type Bf16x4 = Vector<u16, Const<4>>;

#[cube(no_debug_symbols)]
fn one(x: &[Quad], w: &[Bf16x4], y: &mut [f32], lane: u32, #[comptime] k4: u32) {
    let col = CUBE_POS_X;
    let mut acc = Quad::new(0.0);
    let mut i = lane;
    while i < k4 {
        let bits = w[(col * k4 + i) as usize];
        let mut weights = Quad::empty();
        #[unroll]
        for j in 0..4usize {
            weights.insert(j, f32::reinterpret(u32::cast_from(bits.extract(j)) << 16));
        }
        // The stock kernel's `acc += x * w` is contracted to a fused multiply-add.
        acc = fma(x[i as usize], weights, acc);
        i += 32;
    }
    let sum = plane_sum(
        (acc.extract(0usize) + acc.extract(1usize)) + (acc.extract(2usize) + acc.extract(3usize)),
    );
    if lane == 0 {
        y[col as usize] = sum;
    }
}

pub(super) fn source(inputs: u32, outputs: u32) -> Result<CString> {
    let k4 = inputs / 4;
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("project_dense_vec"),
    );
    let scope = &builder.scope;
    macro_rules! buffer {
        ($ty:ty, $slot:literal, $len:expr) => {
            slice::from_raw_parts::<$ty>(
                scope,
                scope.global($slot, None, <$ty>::__expand_as_type(scope)),
                0usize.into_expand(scope),
                (($len) as usize).into_expand(scope),
            )
        };
    }
    let x = buffer!(Quad, 0, k4);
    let w = buffer!(Bf16x4, 2, outputs * k4);
    let mut y = buffer!(f32, 3, outputs);
    let attr = BuiltInAttr::ThreadIndexInSIMDgroup;
    let func = scope.state().entry_func;
    let id = func.push_argument(scope.ctx(), attr.ty(scope.ctx()));
    func.set_arg_attr(scope.ctx(), id, &ATTR_BUILTIN_ATTRIBUTE, Box::new(attr));
    one::expand(scope, &x, &w, &mut y, scope.kernel_arg(id).into(), k4);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower one-row Metal dense projection"))?;
    CString::new(kernel.source)
        .map_err(|_| Error::Invalid("invalid one-row Metal dense projection source"))
}

#[cfg(all(test, tensil_cubecl))]
#[test]
fn lowers_to_the_checked_in_source() -> Result<()> {
    let text = include_str!("../../tests/generated/dense-8960.metal");
    crate::broadcast_binary::assert_source(&source(8960, 1536)?, text);
    Ok(())
}
