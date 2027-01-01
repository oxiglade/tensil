use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};

#[cube(no_debug_symbols)]
fn block(x: &[f32], start: usize, packed: &mut [u32], out: usize) {
    let mut peak = 0.0f32;
    for i in 0..64usize {
        let a = f32::abs(x[start + i]);
        peak = select(a > peak, a, peak);
    }
    let scale = peak / 127.0;
    packed[out] = u32::reinterpret(scale);
    for word in 0..16usize {
        let mut bits = 0u32;
        if scale != 0.0 {
            for byte in 0..4usize {
                let q = x[start + word * 4 + byte] / scale;
                // CubeCL round emits rint (ties to even); Rust rounds ties away from zero.
                let a = select(f32::abs(q) > 0.0, f32::abs(q), 0.0f32);
                let whole = f32::floor(a);
                let mag = i32::cast_from(whole) + select(a - whole >= 0.5, 1i32, 0i32);
                // Match the saturating i8 cast even when the scale is subnormal.
                let code = select(q < 0.0, -i32::min(mag, 128), i32::min(mag, 127));
                bits |= (u32::cast_from(code) & 255) << (byte as u32 * 8);
            }
        }
        packed[out + 1 + word] = bits;
    }
}

#[cube(no_debug_symbols)]
fn pack_kv(k: &[f32], v: &[f32], packed: &mut [u32]) {
    let i = ABSOLUTE_POS_X as usize;
    let start = (i / 16 * 8 + i % 8) * 64;
    if i % 16 < 8 {
        block(k, start, packed, i * 17);
    } else {
        block(v, start, packed, i * 17);
    }
}

pub fn source() -> Result<String, String> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(256).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("pack_kv"),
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
    pack_kv::expand(
        scope,
        &buffer!(f32, 0),
        &buffer!(f32, 1),
        &mut buffer!(u32, 2),
    );
    CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map(|kernel| kernel.source)
        .map_err(|e| format!("{e:?}"))
}
