use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};

#[cube(no_debug_symbols)]
fn normalize(
    data: &mut [f32],
    scale: &[f32],
    rot: &[f32],
    base: usize,
    row: usize,
    #[comptime] width: usize,
) {
    // One lane owns both halves of a rotary pair and all its remaining columns.
    let lane = UNIT_POS as usize;
    let mut sum = 0.0f32;
    #[unroll]
    for i in 0..width / 32 {
        let x = data[base + lane + i * 32];
        sum += x * x;
    }
    let inv = 1.0 / f32::sqrt(plane_sum(sum) / (width as f32) + 1e-6);
    let a = data[base + lane] * inv * scale[lane];
    let b = data[base + lane + 32] * inv * scale[lane + 32];
    let c = rot[row * 64 + lane * 2];
    let s = rot[row * 64 + lane * 2 + 1];
    data[base + lane] = a * c - b * s;
    data[base + lane + 32] = a * s + b * c;
    #[unroll]
    for i in 2..width / 32 {
        let j = lane + i * 32;
        data[base + j] = data[base + j] * inv * scale[j];
    }
}

#[cube(no_debug_symbols)]
fn prepare(
    sums: &[f32],
    iq: &mut [f32],
    qg: &mut [f32],
    k: &mut [f32],
    ik_norm: &[f32],
    iq_norm: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    pending: &mut [f32],
    pools: &mut [f32],
    rot: &[f32],
    pool_rot: &[f32],
    dims: &[u32],
) {
    let group = CUBE_POS_X as usize;
    let row = group / 22;
    let head = group % 22;
    let rows = dims[0] as usize;
    if row == rows {
        // A single SIMD group carries the partial sum across all four-row boundaries.
        let offset = dims[1] as usize;
        let lane = UNIT_POS as usize;
        let mut acc = Array::<f32>::new(4usize);
        #[unroll]
        for i in 0..4usize {
            acc[i] = 0.0;
            if offset != 0 {
                acc[i] = pending[lane + i * 32];
            }
        }
        for t in 0..rows {
            #[unroll]
            for i in 0..4usize {
                acc[i] += sums[t * 128 + lane + i * 32];
            }
            if (offset + t) % 4 == 3 {
                let pool = (offset + t) / 4;
                #[unroll]
                for i in 0..4usize {
                    pools[pool * 128 + lane + i * 32] = acc[i] * 0.25;
                    acc[i] = 0.0;
                }
                normalize(pools, ik_norm, pool_rot, pool * 128, pool, 128usize);
            }
        }
        #[unroll]
        for i in 0..4usize {
            pending[lane + i * 32] = acc[i];
        }
    } else if head < 4 {
        normalize(iq, iq_norm, rot, row * 512 + head * 128, row, 128usize);
    } else if head < 20 {
        normalize(
            qg,
            q_norm,
            rot,
            row * 8192 + (head - 4) * 512,
            row,
            256usize,
        );
    } else {
        normalize(k, k_norm, rot, row * 512 + (head - 20) * 256, row, 256usize);
    }
}

pub const NAME: &str = "qsa_prepare";

pub fn source() -> std::io::Result<String> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(NAME),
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
    prepare::expand(
        scope,
        &buffer(0, 16 * 128),
        &mut buffer(1, 16 * 512),
        &mut buffer(2, 16 * 8192),
        &mut buffer(3, 16 * 512),
        &buffer(4, 128),
        &buffer(5, 128),
        &buffer(6, 256),
        &buffer(7, 256),
        &mut buffer(8, 128),
        &mut buffer(9, 4 * 128),
        &buffer(10, 16 * 64),
        &buffer(11, 4 * 64),
        &slice::from_raw_parts::<u32>(
            scope,
            scope.global(12, None, u32::__expand_as_type(scope)),
            0usize.into_expand(scope),
            2usize.into_expand(scope),
        ),
    );
    CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map(|kernel| kernel.source)
        .map_err(|e| std::io::Error::other(format!("{e:?}")))
}
