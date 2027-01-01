use cubecl_core::{self as cubecl, prelude::*};

pub const THREADS: u32 = 256;
pub const GATE: &str = "ple_gate";
pub const CONV: &str = "ple_conv";

#[cube(no_debug_symbols)]
fn stream_sum(x: f32) -> f32 {
    let mut partial = Shared::<[f32]>::new_slice(8usize);
    let subtotal = plane_sum(x);
    if UNIT_POS & 31 == 0 {
        partial[(UNIT_POS / 32) as usize] = subtotal;
    }
    sync_cube();
    let mut total = 0.0f32;
    #[unroll]
    for i in 0..8usize {
        total += partial[i];
    }
    total
}

#[cube(no_debug_symbols)]
fn inv_rms(sum: f32) -> f32 {
    1.0 / f32::sqrt(stream_sum(sum) / 2048.0 + 1e-6)
}

#[cube(no_debug_symbols)]
fn gate(streams: &[f32], key: &[f32], value: &[f32], scales: &[f32], work: &mut [f32]) {
    let stream = CUBE_POS_X as usize;
    let base = stream * 2048 + UNIT_POS as usize;
    let mut kk = 0.0f32;
    let mut qq = 0.0f32;
    #[unroll]
    for i in 0..8usize {
        let at = base + i * 256;
        kk += key[at] * key[at];
        qq += streams[at] * streams[at];
    }
    let ks = inv_rms(kk);
    let qs = inv_rms(qq);
    let mut dot = 0.0f32;
    #[unroll]
    for i in 0..8usize {
        let at = base + i * 256;
        let c = at % 8192;
        let k = key[at] * ks * scales[c];
        let q = streams[at] * qs * scales[8192 + c];
        dot += k * q;
    }
    let score = stream_sum(dot) / f32::sqrt(2048.0);
    let mag = f32::sqrt(f32::max(f32::abs(score), 1e-6));
    let z = select(score == 0.0, 0.0f32, select(score < 0.0, -mag, mag));
    let g = 1.0 / (1.0 + f32::exp(-z));

    // The four streams share one value row but have different gates and scales.
    let vbase = stream / 4 * 2048 + UNIT_POS as usize;
    let mut vv = 0.0f32;
    #[unroll]
    for i in 0..8usize {
        let v = g * value[vbase + i * 256];
        vv += v * v;
    }
    let vs = inv_rms(vv);
    #[unroll]
    for i in 0..8usize {
        let at = base + i * 256;
        let v = g * value[vbase + i * 256];
        work[9usize * 8192 + at] = v * vs * scales[16384usize + at % 8192];
        work[9usize * 8192 + CUBE_COUNT_X as usize * 2048 + at] = v;
    }
}

#[cube(no_debug_symbols)]
fn convolve(streams: &mut [f32], taps: &[f32], work: &[f32]) {
    let at = ABSOLUTE_POS_X as usize;
    let c = at % 8192;
    let mut conv = 0.0f32;
    #[unroll]
    for i in 0..4usize {
        conv += work[at + (9usize - i * 3) * 8192] * taps[c * 4 + 3 - i];
    }
    let gated = work[9usize * 8192 + CUBE_COUNT_X as usize * 256 + at];
    streams[at] += gated + conv / (1.0 + f32::exp(-conv));
}

pub fn definition(entry: &'static str) -> KernelDefinition {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(THREADS).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(entry),
    );
    let scope = &builder.scope;
    let buffer = |slot| {
        slice::from_raw_parts::<f32>(
            scope,
            scope.global(slot, None, f32::__expand_as_type(scope)),
            0usize.into_expand(scope),
            usize::MAX.into_expand(scope),
        )
    };
    match entry {
        GATE => gate::expand(
            scope,
            &buffer(0),
            &buffer(1),
            &buffer(2),
            &buffer(3),
            &mut buffer(4),
        ),
        CONV => convolve::expand(scope, &mut buffer(0), &buffer(1), &buffer(2)),
        _ => unreachable!(),
    }
    builder.build()
}
