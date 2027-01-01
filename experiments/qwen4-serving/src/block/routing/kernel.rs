use cubecl_core::{self as cubecl, prelude::*};

#[cube(no_debug_symbols)]
fn route(scores: &[f32], ids: &mut [u32], weights: &mut [f32]) {
    let row = CUBE_POS_X as usize;
    let lane = UNIT_POS as usize;
    let mut max = scores[row * 256 + lane];
    #[unroll]
    for i in 1..8usize {
        max = max.max(scores[row * 256 + lane + i * 32]);
    }
    let peak = plane_max(max);
    let mut exp = Shared::<[f32]>::new_slice(256usize);
    #[unroll]
    for i in 0..8usize {
        let j = lane + i * 32;
        exp[j] = f32::exp(scores[row * 256 + j] - peak);
    }
    sync_cube();
    // Keep tensil's summation order. Rounding during softmax can create ties.
    let mut sum = 0.0f32;
    for i in 0..256usize {
        sum += exp[i];
    }
    let mut p = Array::<f32>::new(8usize);
    #[unroll]
    for i in 0..8usize {
        p[i] = exp[lane + i * 32] / sum;
    }
    let mut selected = 0.0f32;
    let mut total = 0.0f32;
    for slot in 0..8usize {
        let mut best = 0.0f32;
        // A NaN softmax leaves id 256 for the expert kernel's bounds check.
        let mut id = 256u32;
        #[unroll]
        for j in 0..8usize {
            let i = 7usize - j;
            let take = p[i] >= best;
            id = select(take, (lane + i * 32) as u32, id);
            best = select(take, p[i], best);
        }
        let value = plane_max(best);
        let winner = plane_min(select(best == value, id, 256u32));
        #[unroll]
        for i in 0..8usize {
            p[i] = select((lane + i * 32) as u32 == winner, -1.0f32, p[i]);
        }
        total += value;
        if lane == slot {
            ids[row * 8 + slot] = winner;
            selected = value;
        }
    }
    if lane < 8 {
        weights[row * 8 + lane] = selected / total;
    }
}

#[cube(no_debug_symbols)]
fn swiglu(gate: &mut [f32], up: &[f32]) {
    let i = ABSOLUTE_POS_X as usize;
    let g = gate[i];
    gate[i] = g * (1.0 / (1.0 + f32::exp(-g))) * up[i];
}

#[cube(no_debug_symbols)]
fn combine(experts: &[f32], weights: &[f32], shared: &[f32], router: &[f32], out: &mut [f32]) {
    let i = ABSOLUTE_POS_X as usize;
    let row = i / 2048;
    let mut sum = 0.0f32;
    #[unroll]
    for slot in 0..8usize {
        let route = row * 8 + slot;
        sum += weights[route] * experts[route * 2048 + i % 2048];
    }
    out[i] = sum + (1.0 / (1.0 + f32::exp(-router[row]))) * shared[i];
}

pub const ROUTE: &str = "qwen4_route";
pub const SWIGLU: &str = "qwen4_shared_swiglu";
pub const COMBINE: &str = "qwen4_combine";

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
    let buffer = |slot, width: usize| {
        slice::from_raw_parts::<f32>(
            scope,
            scope.global(slot, None, f32::__expand_as_type(scope)),
            0usize.into_expand(scope),
            (16 * width).into_expand(scope),
        )
    };
    match name {
        ROUTE => route::expand(
            scope,
            &buffer(0, 256),
            &mut slice::from_raw_parts::<u32>(
                scope,
                scope.global(1, None, u32::__expand_as_type(scope)),
                0usize.into_expand(scope),
                128usize.into_expand(scope),
            ),
            &mut buffer(2, 8),
        ),
        SWIGLU => swiglu::expand(scope, &mut buffer(0, 512), &buffer(1, 512)),
        COMBINE => combine::expand(
            scope,
            &buffer(0, 8 * 2048),
            &buffer(1, 8),
            &buffer(2, 2048),
            &buffer(3, 1),
            &mut buffer(4, 2048),
        ),
        _ => unreachable!(),
    }
    builder.build()
}
