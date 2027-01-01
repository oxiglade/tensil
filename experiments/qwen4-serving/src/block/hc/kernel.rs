use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};

pub const THREADS: u32 = 256;

#[cube(no_debug_symbols)]
fn normalize(streams: &[f32], scale: &[f32], norm: &mut [f32]) {
    // One threadgroup per stream, with eight SIMD groups per reduction.
    let lane = UNIT_POS as usize;
    let base = CUBE_POS_X as usize * 2048 + lane;
    let mut partial = Shared::<[f32]>::new_slice(8usize);
    let mut sum = 0.0f32;
    #[unroll]
    for i in 0..8usize {
        let x = streams[base + i * 256];
        sum += x * x;
    }
    let subtotal = plane_sum(sum);
    if lane & 31 == 0 {
        partial[lane / 32] = subtotal;
    }
    sync_cube();
    let mut total = 0.0f32;
    #[unroll]
    for i in 0..8usize {
        total += partial[i];
    }
    let inv = 1.0 / f32::sqrt(total / 2048.0 + 1e-6);
    #[unroll]
    for i in 0..8usize {
        let at = base + i * 256;
        norm[at] = streams[at] * inv * scale[at % 8192];
    }
}

#[cube(no_debug_symbols)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + f32::exp(-x))
}

#[cube(no_debug_symbols)]
fn activate(down: &[f32], low: &mut [f32], #[comptime] stride: usize) {
    let row = CUBE_POS_X as usize;
    let lane = UNIT_POS as usize;
    let at = row * stride + lane;
    let x = down[at] * 0.25;
    low[row * 256 + lane] = x * sigmoid(x);
}

#[cube(no_debug_symbols)]
fn down_inject(down: &[f32], low: &mut [f32], gates: &mut [f32]) {
    activate(down, low, 260usize);
    let row = CUBE_POS_X as usize;
    let lane = UNIT_POS as usize;
    if lane < 4 {
        gates[row * 4 + lane] = 2.0 * sigmoid(down[row * 260 + 256 + lane] * 0.25);
    }
}

#[cube(no_debug_symbols)]
fn combine(norm: &[f32], logits: &[f32], mixed: &mut [f32]) {
    let i = ABSOLUTE_POS_X as usize;
    let base = i / 2048 * 8192 + i % 2048;
    let mut sum = 0.0f32;
    #[unroll]
    for s in 0..4usize {
        let at = base + s * 2048;
        sum += norm[at] * sigmoid(logits[at]) * 0.25;
    }
    mixed[i] = sum;
}

#[cube(no_debug_symbols)]
fn inject(streams: &mut [f32], gates: &[f32], output: &[f32]) {
    let i = ABSOLUTE_POS_X as usize;
    streams[i] += gates[i / 2048] * output[i / 8192 * 2048 + i % 2048];
}

pub fn source(entry: &'static str) -> std::io::Result<String> {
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
        "hc_norm" => normalize::expand(scope, &buffer(0), &buffer(1), &mut buffer(2)),
        "hc_down" => down_inject::expand(scope, &buffer(0), &mut buffer(1), &mut buffer(2)),
        "hc_head" => activate::expand(scope, &buffer(0), &mut buffer(1), 256),
        "hc_mix" => combine::expand(scope, &buffer(0), &buffer(1), &mut buffer(2)),
        "hc_inject" => inject::expand(scope, &mut buffer(0), &buffer(1), &buffer(2)),
        _ => unreachable!(),
    }
    CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map(|kernel| kernel.source)
        .map_err(|e| std::io::Error::other(format!("{e:?}")))
}
