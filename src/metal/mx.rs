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

pub type Quad = Vector<f32, Const<4>>;
pub type Pair = Vector<u16, Const<2>>;

// On the M2, Metal reads a decode table faster than it computes the value, and CubeCL cannot
// declare a `constant` table, so lanes 0 to 15 fill one in threadgroup memory before the loop.
#[cube(no_debug_symbols)]
pub(super) fn e2m1(lane: u32) -> Shared<[f32]> {
    let mut table = Shared::<[f32]>::new_slice(16usize);
    if lane < 16 {
        let halves = (0xc8643210u32 >> ((lane & 7) * 4)) & 15;
        let m = f32::cast_from(halves) * 0.5;
        table[lane as usize] = select(lane >= 8, -m, m);
    }
    sync_cube();
    table
}

#[cube(no_debug_symbols)]
pub(super) fn unpack(bits: u16, scale: f32, table: &mut [f32]) -> Quad {
    let mut values = Quad::empty();
    #[unroll]
    for i in 0..4usize {
        let code = (u32::cast_from(bits) >> (4 * i as u32)) & 15;
        values.insert(i, table[code as usize] * scale);
    }
    values
}

#[cube(no_debug_symbols)]
pub fn one(
    x: &[Quad],
    codes: &[u16],
    y: &mut [f32],
    scales: &[u8],
    lane: u32,
    #[comptime] groups: u32,
) {
    let mut table = e2m1(lane);
    let col = CUBE_POS_X;
    let mut sum = 0.0f32;
    let mut k = lane;
    while k < groups * 8 {
        let pos = col * (groups * 8) + k;
        let scale = f32::reinterpret(u32::cast_from(scales[(pos / 8) as usize]) << 23);
        sum += unpack(codes[pos as usize], scale, &mut table).dot(x[k as usize]);
        k += 32;
    }
    let result = plane_sum(sum);
    if lane == 0 {
        y[col as usize] = result;
    }
}

#[cube(no_debug_symbols)]
pub fn wide(
    x: &[Quad],
    codes: &[Pair],
    y: &mut [f32],
    scales: &[u8],
    lane: u32,
    #[comptime] groups: u32,
) {
    let mut table = e2m1(lane);
    let col = CUBE_POS_X * 4;
    let mut sums = Quad::new(0.0);
    let mut k = lane * 2;
    while k < groups * 8 {
        let a = x[k as usize];
        let b = x[(k + 1) as usize];
        #[unroll]
        for j in 0..4usize {
            let pos = (col + j as u32) * (groups * 8) + k;
            let pair = codes[(pos / 2) as usize];
            let scale = f32::reinterpret(u32::cast_from(scales[(pos / 8) as usize]) << 23);
            let dots = unpack(pair.extract(0usize), scale, &mut table).dot(a)
                + unpack(pair.extract(1usize), scale, &mut table).dot(b);
            let value = sums.extract(j) + dots;
            sums.insert(j, value);
        }
        k += 64;
    }
    #[unroll]
    for j in 0..4usize {
        let sum = plane_sum(sums.extract(j));
        if lane == 0 {
            y[(col + j as u32) as usize] = sum;
        }
    }
}

pub(super) fn source(groups: u32, outputs: u32, cols: u32) -> Result<CString> {
    let k4 = groups * 8;
    let words = outputs * k4;
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("project_mx_vec"),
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
    let mut y = buffer!(f32, 3, outputs);
    let scales = buffer!(u8, 5, words / 8);
    let lane = || {
        let attr = BuiltInAttr::ThreadIndexInSIMDgroup;
        let func = scope.state().entry_func;
        let id = func.push_argument(scope.ctx(), attr.ty(scope.ctx()));
        func.set_arg_attr(scope.ctx(), id, &ATTR_BUILTIN_ATTRIBUTE, Box::new(attr));
        scope.kernel_arg(id).into()
    };
    if cols == 4 {
        let codes = buffer!(Pair, 2, words / 2);
        wide::expand(scope, &x, &codes, &mut y, &scales, lane(), groups);
    } else {
        let codes = buffer!(u16, 2, words);
        one::expand(scope, &x, &codes, &mut y, &scales, lane(), groups);
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower one-row Metal MXFP4"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid one-row Metal MXFP4 source"))
}

#[cfg(all(test, tensil_cubecl))]
#[test]
fn lowers_to_the_checked_in_source() -> Result<()> {
    for (cols, text) in [
        (1, include_str!("../../tests/generated/mx-90-cols1.metal")),
        (4, include_str!("../../tests/generated/mx-90-cols4.metal")),
    ] {
        // Buffer lengths stay out of unchecked Metal text, so both output counts share one text.
        for outputs in [2880, 5760] {
            crate::broadcast_binary::assert_source(&source(90, outputs, cols)?, text);
        }
    }
    Ok(())
}
