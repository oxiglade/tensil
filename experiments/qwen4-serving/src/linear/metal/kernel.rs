use cubecl_core::{self as cubecl, prelude::*};

#[cube(no_debug_symbols)]
fn convolve(qkvz: &[f32], taps: &[f32], history: &mut [f32], qkv: &mut [f32], rows: &[u32]) {
    let ch = ABSOLUTE_POS_X as usize;
    let mut a = history[ch * 3];
    let mut b = history[ch * 3 + 1];
    let mut c = history[ch * 3 + 2];
    for row in 0..rows[0] as usize {
        let x = qkvz[row * 12288 + ch];
        let y =
            a * taps[ch * 4] + b * taps[ch * 4 + 1] + c * taps[ch * 4 + 2] + x * taps[ch * 4 + 3];
        qkv[row * 8192 + ch] = y / (1.0 + f32::exp(-y));
        a = b;
        b = c;
        c = x;
    }
    history[ch * 3] = a;
    history[ch * 3 + 1] = b;
    history[ch * 3 + 2] = c;
}

#[cube(no_debug_symbols)]
fn gate(qkvz: &[f32], norm: &[f32], delta: &[f32], out: &mut [f32]) {
    let head = CUBE_POS_X as usize;
    let row = CUBE_POS_Y as usize;
    let base = row * 4096 + head * 128;
    let z = row * 12288 + 8192 + head * 128;
    let mut sum = 0.0f32;
    #[unroll]
    for i in 0..4usize {
        let x = delta[base + UNIT_POS as usize + i * 32];
        sum += x * x;
    }
    let scale = 1.0 / f32::sqrt(plane_sum(sum) / 128.0 + 1e-6);
    #[unroll]
    for i in 0..4usize {
        let j = UNIT_POS as usize + i * 32;
        out[base + j] = delta[base + j] * scale * norm[j] / (1.0 + f32::exp(-qkvz[z + j]));
    }
}

pub const CONV: &str = "qwen4_conv";
pub const GATE: &str = "qwen4_gate";

pub fn definition(name: &'static str) -> KernelDefinition {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(name),
    );
    let scope = &builder.scope;
    let buffer = |slot, len: usize| {
        slice::from_raw_parts::<f32>(
            scope,
            scope.global(slot, None, f32::__expand_as_type(scope)),
            0usize.into_expand(scope),
            len.into_expand(scope),
        )
    };
    let qkvz = buffer(0, 16 * 12288);
    match name {
        CONV => convolve::expand(
            scope,
            &qkvz,
            &buffer(1, 8192 * 4),
            &mut buffer(2, 8192 * 3),
            &mut buffer(3, 16 * 8192),
            &slice::from_raw_parts::<u32>(
                scope,
                scope.global(4, None, u32::__expand_as_type(scope)),
                0usize.into_expand(scope),
                1usize.into_expand(scope),
            ),
        ),
        GATE => gate::expand(
            scope,
            &qkvz,
            &buffer(1, 128),
            &buffer(2, 16 * 4096),
            &mut buffer(3, 16 * 4096),
        ),
        _ => unreachable!(),
    }
    builder.build()
}
