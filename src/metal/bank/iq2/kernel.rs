use cubecl_core::{self as cubecl, prelude::*};

#[cube(no_debug_symbols)]
fn word(w: &[u8], at: usize) -> u32 {
    u32::cast_from(w[at]) | (u32::cast_from(w[at + 1]) << 8)
}

// Widen finite scales without relying on half subnormal arithmetic.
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
fn project(
    x: &[f32],
    y: &mut [f32],
    ids: &[u32],
    w: &[u8],
    lut: &[u8],
    error: &[Atomic<u32>],
    s: &[u32],
    #[comptime] xs: bool,
) {
    let col = ABSOLUTE_POS_X as usize;
    let slot = ABSOLUTE_POS_Y as usize;
    let token = ABSOLUTE_POS_Z as usize;
    let k = s[0] as usize;
    let n = s[1] as usize;
    let route = token * s[3] as usize + slot;
    let out = route * n + col;
    let expert = ids[token * s[6] as usize + slot];
    if expert >= s[2] {
        error[0].store(1u32);
        y[out] = 0.0;
    } else {
        let row = select(s[4] != 0, route, token);
        let blocks = k / 256;
        let stride = comptime![if xs { 74usize } else { 82usize }];
        let first = (expert as usize * n + col) * blocks;
        let mut sum = 0.0f32;
        for b in 0..blocks {
            let base = (first + b) * stride;
            let d = scale(word(w, base));
            for g in 0..32usize {
                let scales = u32::cast_from(w[base + stride - 8 + g / 4]);
                let level = (scales >> (((g / 2) % 2) as u32 * 4)) & 15;
                let dl = d * (0.5 + f32::cast_from(level)) * 0.25;
                let (grid, signs) = if comptime![xs] {
                    let q = word(w, base + 2 + 2 * g);
                    (q & 511, u32::cast_from(lut[4096 + (q >> 9) as usize]))
                } else {
                    let high = u32::cast_from(w[base + 66 + g / 4]);
                    let index = u32::cast_from(w[base + 2 + g])
                        | (((high >> ((g % 4) as u32 * 2)) & 3) << 8);
                    (index, u32::cast_from(w[base + 34 + g]))
                };
                for j in 0..8usize {
                    let mag = f32::cast_from(lut[grid as usize * 8 + j]);
                    let v = dl * mag * select(((signs >> j as u32) & 1) != 0, -1.0f32, 1.0f32);
                    sum += v * x[row * k + b * 256 + g * 8 + j];
                }
            }
        }
        y[out] = sum;
    }
}

pub fn definition(xs: bool) -> KernelDefinition {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(if xs { "project_iq2xs" } else { "project_iq2s" }),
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
    let x = buffer!(f32, 0);
    let mut y = buffer!(f32, 1);
    project::expand(
        scope,
        &x,
        &mut y,
        &buffer!(u32, 2),
        &buffer!(u8, 3),
        &buffer!(u8, 4),
        &buffer!(Atomic<u32>, 5),
        &buffer!(u32, 6),
        xs,
    );
    builder.build()
}
