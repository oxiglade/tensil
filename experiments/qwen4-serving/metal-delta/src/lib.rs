use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};

#[cfg(target_os = "macos")]
pub mod host;

/// One threadgroup per (value head, value channel), one SIMD group per threadgroup.
pub const GROUPS: u32 = 32 * 128;
pub const THREADS: u32 = 32;
pub const MAX_ROWS: usize = 16;

#[cube(no_debug_symbols)]
fn decode(
    qkv: &[f32],
    ba: &[f32],
    rate: &[f32],
    bias: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    rows: &[u32],
) {
    let col = CUBE_POS_X;
    let h = col / 128;
    let mut s = Array::<f32>::new(4usize);
    #[unroll]
    for i in 0..4u32 {
        s[i as usize] = state[(col * 128 + UNIT_POS + i * 32) as usize];
    }
    let mut row = 0u32;
    while row < rows[0] {
        let base = row * 8192 + (h % 16) * 128 + UNIT_POS;
        let param = row * 64 + h;
        let x = ba[(32 + param) as usize] + bias[h as usize];
        let z = f32::exp(-f32::abs(x));
        let u = 1.0 + z;
        let tail = if u == 1.0 {
            z
        } else {
            f32::ln(u) * (z / (u - 1.0))
        };
        let decay = f32::exp(rate[h as usize] * (x.max(0.0) + tail));
        let beta = 1.0 / (1.0 + f32::exp(-ba[param as usize]));

        let mut q = Array::<f32>::new(4usize);
        let mut k = Array::<f32>::new(4usize);
        let mut qq = 0.0f32;
        let mut kk = 0.0f32;
        #[unroll]
        for i in 0..4u32 {
            let j = i as usize;
            q[j] = qkv[(base + i * 32) as usize];
            k[j] = qkv[(2048 + base + i * 32) as usize];
            qq += q[j] * q[j];
            kk += k[j] * k[j];
            s[j] *= decay;
        }
        let qs = 1.0 / f32::sqrt(plane_sum(qq) + 1e-6) / f32::sqrt(128.0);
        let ks = 1.0 / f32::sqrt(plane_sum(kk) + 1e-6);
        let mut prediction = 0.0f32;
        #[unroll]
        for j in 0..4usize {
            k[j] *= ks;
            prediction += k[j] * s[j];
        }
        let correction = (qkv[(row * 8192 + 4096 + col) as usize] - plane_sum(prediction)) * beta;
        let mut y = 0.0f32;
        #[unroll]
        for i in 0..4u32 {
            let j = i as usize;
            let next = s[j] + k[j] * correction;
            s[j] = next;
            y += (q[j] * qs) * next;
        }
        let sum = plane_sum(y);
        if UNIT_POS == 0 {
            out[(row * 4096 + col) as usize] = sum;
        }
        row += 1;
    }
    #[unroll]
    for i in 0..4u32 {
        state[(col * 128 + UNIT_POS + i * 32) as usize] = s[i as usize];
    }
}

/// Slots 0–5: f32 QKV [rows,8192], beta|alpha [rows,64], rate [32], dt bias [32],
/// state [32,128 values,128 keys], output [rows,4096]. Slot 6: u32 row count.
pub fn source() -> String {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(THREADS).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("qwen4_delta"),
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
    decode::expand(
        scope,
        &buffer(0, MAX_ROWS * 8192),
        &buffer(1, MAX_ROWS * 64),
        &buffer(2, 32),
        &buffer(3, 32),
        &mut buffer(4, 524288),
        &mut buffer(5, MAX_ROWS * 4096),
        &slice::from_raw_parts::<u32>(
            scope,
            scope.global(6, None, u32::__expand_as_type(scope)),
            0usize.into_expand(scope),
            1usize.into_expand(scope),
        ),
    );
    CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .unwrap()
        .source
}
