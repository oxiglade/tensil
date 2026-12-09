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

// The mantissa in [0.5, 1) of a positive normal float's bits, as frexp gives it.
#[cube(no_debug_symbols)]
fn mantissa(bits: u32) -> f32 {
    f32::reinterpret((bits & 0x007fffff) | 0x3f000000)
}

#[cube(no_debug_symbols)]
fn exponent(bits: u32) -> i32 {
    i32::cast_from(bits >> 23) - 126
}

// The hand kernel's multiply(): Metal may flush a subnormal operand or product, so those are
// rounded here from the exact mantissa product.
#[cube(no_debug_symbols)]
fn multiply(a: f32, b: f32) -> f32 {
    let (ua, ub) = (u32::reinterpret(a), u32::reinterpret(b));
    let (aa, bb) = (ua & 0x7fffffff, ub & 0x7fffffff);
    let sign = (ua ^ ub) & 0x80000000;
    let mut out = a * b;
    if aa != 0 && bb != 0 && (aa < 0x00800000 || bb < 0x00800000 || (aa >> 23) + (bb >> 23) < 128) {
        if is_nan(a) | is_nan(b) {
            out = f32::reinterpret(0x7fc00000u32);
        } else if a.is_inf() | b.is_inf() {
            out = f32::reinterpret(sign | 0x7f800000);
        } else {
            let (sa, sb) = (aa < 0x00800000, bb < 0x00800000);
            let na = select(sa, u32::reinterpret(f32::cast_from(aa)), aa);
            let nb = select(sb, u32::reinterpret(f32::cast_from(bb)), bb);
            let (ma, mb) = (mantissa(na), mantissa(nb));
            let e = exponent(na) + exponent(nb) - select(sa, 149, 0) - select(sb, 149, 0);
            let product = ma * mb;
            if e > -125 {
                out = f32::reinterpret(sign | u32::reinterpret(f32::ldexp(product, e)));
            } else {
                let units = f32::ldexp(product, e + 149);
                let mut rounded = f32::round(units);
                if f32::abs(units - rounded) == 0.5 {
                    // A halfway case is resolved by the bits the mantissa multiply lost.
                    let error = fma(ma, mb, -product);
                    if error != 0.0 {
                        rounded = f32::floor(units) + select(error > 0.0, 1.0, 0.0);
                    }
                }
                out = f32::reinterpret(sign | u32::cast_from(rounded));
            }
        }
    }
    out
}

#[cube(no_debug_symbols)]
fn binary(a: f32, b: f32, #[comptime] op: u32, #[comptime] metal: bool) -> f32 {
    match comptime![op] {
        64 => a + b,
        65 => a - b,
        66 => {
            if comptime![metal] {
                multiply(a, b)
            } else {
                a * b
            }
        }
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
    #[comptime] metal: bool,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let bi = i / width * br + i % width * bc;
        out[i as usize] = binary(a[i as usize], b[bi as usize], op, metal);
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
    let metal = match target {
        #[cfg(any(tensil_cuda, test))]
        Target::Cuda => false,
        #[cfg(any(tensil_metal, test))]
        Target::Metal => true,
    };
    broadcast_add::expand(
        scope, &a, &b, &mut out, count, spec.width, spec.br, spec.bc, spec.op, metal,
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
