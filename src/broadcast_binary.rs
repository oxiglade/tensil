use crate::{pointwise::PointSpec, Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target};
use std::ffi::CString;

pub(crate) const THREADS: u32 = 128;

// Orders FP32 by its bits, as the hand kernels do: Metal compares may flush a subnormal to zero.
#[cube(no_debug_symbols)]
fn order_key(x: f32) -> i32 {
    let bits = u32::reinterpret(x);
    let magnitude = i32::cast_from(bits & 0x7fffffff);
    select(bits >> 31 != 0, -magnitude, magnitude)
}

#[cube(no_debug_symbols)]
fn is_nan(x: f32) -> bool {
    (u32::reinterpret(x) & 0x7fffffff) > 0x7f800000
}

// Propagates a NaN in `a`; otherwise a NaN in `b` or a tie, ±0 included, picks `b`.
#[cube(no_debug_symbols)]
fn extreme(a: f32, b: f32, #[comptime] max: bool) -> f32 {
    let (ka, kb) = (order_key(a), order_key(b));
    let wins = if comptime![max] { ka > kb } else { ka < kb };
    select(is_nan(a) | (!is_nan(b) & wins), a, b)
}

#[cube(no_debug_symbols)]
fn binary(a: f32, b: f32, #[comptime] op: u32) -> f32 {
    match comptime![op] {
        64 => a + b,
        65 => a - b,
        67 => a / b,
        71 => extreme(a, b, true),
        72 => extreme(a, b, false),
        _ => unreachable!(),
    }
}

#[cube(no_debug_symbols)]
fn broadcast_add(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    count: u32,
    #[comptime] width: u32,
    #[comptime] br: u32,
    #[comptime] bc: u32,
    #[comptime] op: u32,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let bi = i / width * br + i % width * bc;
        out[i as usize] = binary(a[i as usize], b[bi as usize], op);
    }
}

pub(crate) enum Target {
    #[cfg(any(tensil_cuda, test))]
    Cuda,
    #[cfg(any(tensil_metal, test))]
    Metal,
}

pub(crate) fn source(spec: PointSpec, target: Target) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(THREADS).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("broadcast_add"),
    );
    let scope = &builder.scope;
    // Tensil binds device pointers, not CubeCL's slice metadata. The launch bounds all accesses.
    let buffer = |slot| {
        let ptr = scope.global(slot, None, f32::__expand_as_type(scope));
        slice::from_raw_parts::<f32>(
            scope,
            ptr,
            0usize.into_expand(scope),
            (u32::MAX as usize).into_expand(scope),
        )
    };
    let (a, mut out, b) = (buffer(0), buffer(1), buffer(2));
    let count = match target {
        #[cfg(any(tensil_cuda, test))]
        Target::Cuda => {
            use cubecl::ir::FuncOpExt;
            let ty = u32::__expand_as_type(scope);
            let id = scope.state().entry_func.push_argument(scope.ctx(), ty);
            scope.kernel_arg(id).into()
        }
        // dispatchThreads covers exactly the live elements.
        #[cfg(any(tensil_metal, test))]
        Target::Metal => u32::MAX.into_expand(scope),
    };
    broadcast_add::expand(
        scope, &a, &b, &mut out, count, spec.width, spec.br, spec.bc, spec.op,
    );
    let def = builder.build();
    let options = Default::default();
    let kernel = match target {
        #[cfg(any(tensil_cuda, test))]
        Target::Cuda => CppCompiler::<target::Cuda>::default().compile(def, &options),
        #[cfg(any(tensil_metal, test))]
        Target::Metal => CppCompiler::<target::Metal>::default().compile(def, &options),
    }
    .map_err(|_| Error::Device("could not lower broadcast add"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid broadcast add source"))
}

#[cfg(test)]
pub(crate) fn assert_source(got: &std::ffi::CStr, want: &str) {
    let got = got.to_str().unwrap();
    let lines = got.split('\n').zip(want.split('\n'));
    let same = lines.take_while(|(got, want)| got == want).count();
    assert!(
        got == want,
        "line {}: got {:?}, want {:?}",
        same + 1,
        got.split('\n').nth(same),
        want.split('\n').nth(same)
    );
}

#[cfg(test)]
#[test]
fn lowers_to_the_checked_in_source() -> Result<()> {
    let check = |width, br, bc, cuda: &str, metal: &str| {
        let spec = PointSpec {
            op: 64,
            width,
            queries: 0,
            b: 0,
            c: 0,
            br,
            bc,
            cr: 0,
            cc: 0,
            p: 0.,
            q: 0.,
            r: 0.,
            t: 0.,
        };
        assert_source(&source(spec, Target::Cuda)?, cuda);
        assert_source(&source(spec, Target::Metal)?, metal);
        Ok(())
    };
    let cuda = include_str!("../tests/generated/add-17-0-1.cu");
    let metal = include_str!("../tests/generated/add-17-0-1.metal");
    check(17, 0, 1, cuda, metal)?;
    check(
        1,
        1,
        0,
        include_str!("../tests/generated/add-1-1-0.cu"),
        include_str!("../tests/generated/add-1-1-0.metal"),
    )?;
    // Width reaches the text as one literal, so Qwen's bias widths are the 17-wide text with
    // that literal replaced.
    for width in [256, 1536] {
        let literal = |width: u32| format!("uint32_t const v16 = {width};");
        let wide = |text: &str| text.replace(&literal(17), &literal(width));
        check(width, 0, 1, &wide(cuda), &wide(metal))?;
    }
    Ok(())
}
