use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};

#[cube(no_debug_symbols)]
fn index_scores(query: &[f32], pooled: &[f32], dims: &[u32], scores: &mut [f32]) {
    let group = ABSOLUTE_POS_X;
    let b = ABSOLUTE_POS_Z;
    if group < (dims[0] + b) / 4 {
        let mut score = 0.0f32;
        for head in 0..dims[1] {
            let mut dot = 0.0f32;
            for d in 0..128u32 {
                dot += query[((b * dims[1] + head) * 128 + d) as usize]
                    * pooled[(group * 128 + d) as usize];
            }
            score += select(dot > 0.0, dot, 0.0) / f32::sqrt(128.0);
        }
        scores[(b * dims[2] + group) as usize] = score;
    }
}

#[cube(no_debug_symbols)]
fn key(score: f32) -> u32 {
    let bits = u32::reinterpret(score);
    let mag = bits & 0x7fffffffu32;
    let ordered = select(bits >> 31 == 0, 0x80000000u32 + mag, 0x80000000u32 - mag);
    // Reserve zero for masks and padding, and make any visible NaN win the first slot.
    select(
        mag > 0x7f800000u32,
        0xffffffffu32,
        select(bits == 0xff800000u32, 0u32, ordered),
    )
}

#[cube(no_debug_symbols)]
fn sparse_rows(scores: &[f32], length: &[u32], rows: &mut [u32], count: &mut [u32]) {
    let batch = CUBE_POS_Z;
    let len = length[0] + batch;
    let base_score = batch * length[2];
    let base_row = batch * 2051;
    let n = len / 4;
    let t = UNIT_POS;
    let plane = t / 32;
    let mut above = Shared::<[u32]>::new_slice(8usize);
    let mut equal = Shared::<[u32]>::new_slice(8usize);
    let mut keys = Shared::<[u32]>::new_slice(512usize);
    let mut ids = Shared::<[u32]>::new_slice(512usize);

    // Largest key with at least 512 scores at or above it, or zero if under budget.
    let mut cutoff = 0u32;
    if n > 512 {
        let mut bit = 0x80000000u32;
        while bit != 0 {
            let trial = cutoff | bit;
            let mut hits = 0u32;
            let mut i = t;
            while i < n {
                hits += u32::cast_from(key(scores[(base_score + i) as usize]) >= trial);
                i += 256;
            }
            let subtotal = plane_sum(hits);
            if t & 31 == 0 {
                above[plane as usize] = subtotal;
            }
            sync_cube();
            let mut total = 0u32;
            for p in 0..8u32 {
                total += above[p as usize];
            }
            sync_cube();
            cutoff = select(total >= 512, trial, cutoff);
            bit >>= 1;
        }
    }

    // Contiguous runs give earlier groups first claim on the remaining tie slots.
    let start = n * t / 256;
    let end = n * (t + 1) / 256;
    let mut high = 0u32;
    let mut tied = 0u32;
    for i in start..end {
        let k = key(scores[(base_score + i) as usize]);
        high += u32::cast_from(k > cutoff);
        tied += u32::cast_from(k == cutoff && k != 0);
    }
    let mut a = plane_exclusive_sum(high);
    let mut b = plane_exclusive_sum(tied);
    if t % 32 == 31 {
        above[plane as usize] = a + high;
        equal[plane as usize] = b + tied;
    }
    for half in 0..2u32 {
        let j = (t + half * 256) as usize;
        keys[j] = 0;
        ids[j] = 0;
    }
    sync_cube();
    let mut winners = 0u32;
    for p in 0..8u32 {
        let h = above[p as usize];
        let e = equal[p as usize];
        winners += h + e;
        b += h;
        if p < plane {
            a += h;
            b += e;
        }
    }
    for i in start..end {
        let k = key(scores[(base_score + i) as usize]);
        if k > cutoff {
            keys[a as usize] = k;
            ids[a as usize] = i;
            a += 1;
        } else if k == cutoff && k != 0 && b < 512 {
            keys[b as usize] = k;
            ids[b as usize] = i;
            b += 1;
        }
    }
    sync_cube();
    let mut size = 2u32;
    while size <= 512 {
        let mut stride = size / 2;
        while stride != 0 {
            let i = (t + (t & !(stride - 1))) as usize;
            let j = i + stride as usize;
            let (x, y) = (keys[i], keys[j]);
            let (u, v) = (ids[i], ids[j]);
            let swap = (x < y || (x == y && u > v)) != ((i as u32 & size) != 0);
            keys[i] = select(swap, y, x);
            keys[j] = select(swap, x, y);
            ids[i] = select(swap, v, u);
            ids[j] = select(swap, u, v);
            sync_cube();
            stride /= 2;
        }
        size *= 2;
    }
    let groups = u32::min(winners, 512);
    for half in 0..2u32 {
        let j = t + half * 256;
        if j < groups {
            let base = ids[j as usize] * 4;
            for r in 0..4u32 {
                rows[(base_row + j * 4 + r) as usize] = base + r;
            }
        }
    }
    if t < len % 4 {
        rows[(base_row + groups * 4 + t) as usize] = n * 4 + t;
    }
    if t == 0 {
        count[(batch * 2 + 1) as usize] = len - 1;
        count[(batch * 2) as usize] = select(
            keys[0] == 0xffffffffu32,
            0xffffffffu32,
            groups * 4 + len % 4,
        );
    }
}

/// Dispatch 256 threads per group, one grid plane per query in Z. Disable fast math.
/// Slots: query [B,heads,128], pooled keys [complete,128], u32 dimensions
/// [first_valid_len, heads, score_stride], output f32 scores [B,score_stride].
pub fn index_scores_source() -> String {
    source("index_scores")
}

/// Dispatch (1,1,B) groups of 256. Bind scores, the same dimensions, u32 IDs
/// [B,2051] and u32 [B,2] (count, position). A visible NaN sets count to u32::MAX.
pub fn sparse_rows_source() -> String {
    source("sparse_rows")
}

fn source(name: &'static str) -> String {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(256).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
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
    if name == "index_scores" {
        index_scores::expand(
            scope,
            &buffer!(f32, 0),
            &buffer!(f32, 1),
            &buffer!(u32, 2),
            &mut buffer!(f32, 3),
        );
    } else {
        sparse_rows::expand(
            scope,
            &buffer!(f32, 0),
            &buffer!(u32, 1),
            &mut buffer!(u32, 2),
            &mut buffer!(u32, 3),
        );
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .unwrap();
    kernel.source
}
