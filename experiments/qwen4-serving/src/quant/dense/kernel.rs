use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use rlx_gguf::GgmlType;

pub const ROWS: usize = 4;

#[cube(no_debug_symbols)]
fn word(w: &[u8], at: usize) -> u32 {
    u32::cast_from(w[at]) | (u32::cast_from(w[at + 1]) << 8)
}

#[cube(no_debug_symbols)]
fn signed(v: u8) -> f32 {
    f32::cast_from(i32::cast_from(u32::cast_from(v) ^ 128) - 128)
}

// Widen finite GGUF scales without relying on half subnormal arithmetic.
#[cube(no_debug_symbols)]
fn scale(bits: u32) -> f32 {
    let m = bits & 32767;
    let sign = (bits & 32768) << 16;
    let magnitude = select(
        m < 1024,
        f32::cast_from(m) * 5.9604645e-8f32,
        f32::reinterpret((m << 13) + 0x38000000u32),
    );
    f32::reinterpret(u32::reinterpret(magnitude) | sign)
}

#[cube(no_debug_symbols)]
fn weight(w: &[u8], i: usize, #[comptime] kind: u32) -> f32 {
    if comptime![kind == GgmlType::Q6K as u32] {
        let b = i / 256 * 210;
        let lo = u32::cast_from(w[b + i % 256 / 128 * 64 + i % 64]) >> ((i / 64 % 2) as u32 * 4);
        let hi =
            u32::cast_from(w[b + 128 + i % 256 / 128 * 32 + i % 32]) >> ((i / 32 % 4) as u32 * 2);
        let q = i32::cast_from((lo & 15) | ((hi & 3) << 4)) - 32;
        scale(word(w, b + 208)) * signed(w[b + 192 + i % 256 / 16]) * f32::cast_from(q)
    } else if comptime![kind == GgmlType::Q8_0 as u32] {
        let b = i / 32 * 34;
        scale(word(w, b)) * signed(w[b + 2 + i % 32])
    } else if comptime![kind == GgmlType::BF16 as u32] {
        f32::reinterpret(word(w, i * 2) << 16)
    } else {
        f32::reinterpret(word(w, i * 4) | (word(w, i * 4 + 2) << 16))
    }
}

#[cube(no_debug_symbols)]
fn project(x: &[f32], y: &mut [f32], w: &[u8], shape: &[u32], #[comptime] kind: u32) {
    let col = ABSOLUTE_POS_X as usize;
    let first = ABSOLUTE_POS_Y as usize * ROWS;
    let k = shape[0] as usize;
    let n = shape[1] as usize;
    let rows = shape[2] as usize;
    let mut sums = Array::<f32>::new(ROWS);
    #[unroll]
    for r in 0..ROWS {
        sums[r] = 0.0;
    }
    for i in 0..k {
        let v = weight(w, col * k + i, kind);
        #[unroll]
        for r in 0..ROWS {
            if first + r < rows {
                sums[r] += v * x[(first + r) * k + i];
            }
        }
    }
    #[unroll]
    for r in 0..ROWS {
        if first + r < rows {
            y[(first + r) * n + col] = sums[r];
        }
    }
}

pub fn source(kind: GgmlType) -> std::io::Result<String> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("dense_projection"),
    );
    let scope = &builder.scope;
    macro_rules! buffer {
        ($ty:ty,$slot:literal) => {
            slice::from_raw_parts::<$ty>(
                scope,
                scope.global($slot, None, <$ty>::__expand_as_type(scope)),
                0usize.into_expand(scope),
                usize::MAX.into_expand(scope),
            )
        };
    }
    project::expand(
        scope,
        &buffer!(f32, 0),
        &mut buffer!(f32, 1),
        &buffer!(u8, 2),
        &buffer!(u32, 3),
        kind as u32,
    );
    let compiled = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    Ok(compiled.source)
}
