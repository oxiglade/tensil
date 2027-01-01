use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};

const ROWS: u32 = 64;
const STRIDE: u32 = 258;
const IDS: u32 = 2051;
const SPLITS: u32 = IDS.div_ceil(ROWS);

#[cube(no_debug_symbols)]
fn unpack(words: &[u32], base: u32, d: u32) -> f32 {
    let block = base + (d / 64) * 17;
    let scale = f32::reinterpret(words[block as usize]);
    let word = words[(block + 1 + (d % 64) / 4) as usize];
    let byte = (word >> ((d % 4) * 8)) & 255;
    (f32::cast_from(byte ^ 128u32) - 128.0f32) * scale
}

#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn partial(
    qg: &[f32],
    k: &[f32],
    v: &[f32],
    ids: &[u32],
    count: &[u32],
    tmp: &mut [f32],
    pages: &[u32],
    words: &[u32],
    #[comptime] packed: bool,
) {
    let row = CUBE_POS_Z;
    let n = count[(row * 2) as usize];
    if n > IDS {
        return;
    }
    let kv = CUBE_POS_X;
    let part = CUBE_POS_Y;
    let head = kv * 8 + UNIT_POS / 32;
    let lane = UNIT_POS % 32;
    let mut q = Array::<f32>::new(8usize);
    let mut acc = Array::<f32>::new(8usize);
    #[unroll]
    for j in 0..8u32 {
        q[j as usize] = qg[((row * 16 + head) * 512 + j * 32 + lane) as usize];
        acc[j as usize] = 0.0f32;
    }
    let mut peak = f32::reinterpret(0xff7fffffu32);
    let mut sum = 0.0f32;
    let mut i = part * ROWS;
    let end = (i + ROWS).min(n);
    while i < end {
        let id = ids[(row * IDS + i) as usize];
        let mut keys = Array::<f32>::new(8usize);
        let mut values = Array::<f32>::new(8usize);
        let mut at = id * 512;
        let mut historical = false;
        if comptime![packed] {
            at = row * 512;
            historical = id != count[(row * 2 + 1) as usize];
        }
        if historical {
            let base = pages[(id / 256) as usize] + (id % 256) * 272 + kv * 68;
            #[unroll]
            for j in 0..8u32 {
                keys[j as usize] = unpack(words, base, lane + j * 32);
                values[j as usize] = unpack(words, base + 136, lane + j * 32);
            }
        } else {
            #[unroll]
            for j in 0..8u32 {
                let offset = at + kv * 256 + lane + j * 32;
                keys[j as usize] = k[offset as usize];
                values[j as usize] = v[offset as usize];
            }
        }
        let mut dot = 0.0f32;
        #[unroll]
        for j in 0..8u32 {
            dot += q[j as usize] * keys[j as usize];
        }
        let score = plane_sum(dot) * 0.0625f32;
        let next = peak.max(score);
        let old = (peak - next).exp();
        let w = (score - next).exp();
        sum = sum * old + w;
        #[unroll]
        for j in 0..8u32 {
            acc[j as usize] = acc[j as usize] * old + w * values[j as usize];
        }
        peak = next;
        i += 1;
    }
    let base = ((row * SPLITS + part) * 16 + head) * STRIDE;
    if lane == 0 {
        tmp[base as usize] = peak;
        tmp[(base + 1) as usize] = sum;
    }
    #[unroll]
    for j in 0..8u32 {
        tmp[(base + 2 + lane + j * 32) as usize] = acc[j as usize];
    }
}

#[cube(no_debug_symbols)]
fn merge(qg: &[f32], tmp: &[f32], count: &[u32], out: &mut [f32]) {
    let row = CUBE_POS_Z;
    let n = count[(row * 2) as usize];
    if n > IDS {
        return;
    }
    let head = CUBE_POS_X;
    let d = UNIT_POS;
    let mut peak = f32::reinterpret(0xff7fffffu32);
    let mut sum = 0.0f32;
    let mut acc = 0.0f32;
    let mut part = 0u32;
    while part * ROWS < n {
        let base = ((row * SPLITS + part) * 16 + head) * STRIDE;
        let score = tmp[base as usize];
        let next = peak.max(score);
        let old = (peak - next).exp();
        let w = (score - next).exp();
        sum = sum * old + w * tmp[(base + 1) as usize];
        acc = acc * old + w * tmp[(base + 2 + d) as usize];
        peak = next;
        part += 1;
    }
    let h = row * 16 + head;
    let gate = qg[(h * 512 + 256 + d) as usize];
    out[(h * 256 + d) as usize] = (acc / sum.max(1.0f32)) * (1.0f32 / (1.0f32 + (-gate).exp()));
}

pub fn sources() -> [(&'static str, String); 3] {
    ["qsa_partial", "qsa_merge", "qsa_int8"].map(|name| {
        let builder = KernelBuilder::new(
            KernelSettings::new(
                CubeDim::new_1d(256).into(),
                ExecutionMode::Unchecked,
                AddressType::U32,
            )
            .no_contraction()
            .no_debug_info()
            .kernel_name(name),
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
        let qg = buffer!(f32, 0);
        if name != "qsa_merge" {
            let packed = name == "qsa_int8";
            let k = buffer!(f32, 1);
            let v = buffer!(f32, 2);
            let ids = buffer!(u32, 3);
            let count = buffer!(u32, 4);
            let mut tmp = buffer!(f32, 5);
            let pages = packed.then(|| buffer!(u32, 6));
            let words = packed.then(|| buffer!(u32, 7));
            partial::expand(
                scope,
                &qg,
                &k,
                &v,
                &ids,
                &count,
                &mut tmp,
                pages.as_ref().unwrap_or(&count),
                words.as_ref().unwrap_or(&count),
                packed,
            );
        } else {
            merge::expand(
                scope,
                &qg,
                &buffer!(f32, 1),
                &buffer!(u32, 2),
                &mut buffer!(f32, 3),
            );
        }
        let kernel = CppCompiler::<Metal>::default()
            .compile(builder.build(), &Default::default())
            .unwrap();
        (name, kernel.source)
    })
}
