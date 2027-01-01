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
fn swiglu(up: &[f32], gate: &mut [f32]) {
    let i = ABSOLUTE_POS_X as usize;
    let g = gate[i];
    gate[i] = g * (1.0 / (1.0 + f32::exp(-g))) * up[i];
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
    #[comptime] iq3: bool,
    #[comptime] grouped: bool,
) {
    let col = ABSOLUTE_POS_X as usize;
    let slot = ABSOLUTE_POS_Y as usize;
    let token = ABSOLUTE_POS_Z as usize;
    let k = s[0] as usize;
    let n = s[1] as usize;
    let (expert, route, other) = if comptime![grouped] {
        (
            ids[slot * 3],
            ids[slot * 3 + 1] as usize,
            ids[slot * 3 + 2] as usize,
        )
    } else {
        let r = token * s[3] as usize + slot;
        (ids[r], r, r)
    };
    let out = route * n + col;
    if expert >= s[2] {
        error[0].store(1u32);
        y[out] = 0.0;
        if comptime![grouped] && other != route {
            y[other * n + col] = 0.0;
        }
    } else {
        let row = if comptime![grouped] {
            select(s[4] != 0, route, route / 8)
        } else {
            select(s[4] != 0, route, token)
        };
        let second = select(s[4] != 0, other, other / 8);
        let blocks = k / 256;
        let stride = comptime![if iq3 {
            98usize
        } else if xs {
            74usize
        } else {
            82usize
        }];
        let first = (expert as usize * n + col) * blocks;
        let mut sum = 0.0f32;
        let mut sum2 = 0.0f32;
        for b in 0..blocks {
            let base = (first + b) * stride;
            let d = scale(word(w, base));
            if comptime![iq3] {
                for group in 0..8usize {
                    // Four 7-bit sign indices and a 4-bit scale per 32 weights.
                    let p = base + 66 + group * 4;
                    let aux = word(w, p) | (word(w, p + 2) << 16);
                    let dl = d * (0.5 + f32::cast_from(aux >> 28)) * 0.5;
                    for i in 0..4usize {
                        let signs =
                            u32::cast_from(lut[1024 + ((aux >> (i as u32 * 7)) & 127) as usize]);
                        let g = group * 4 + i;
                        for half in 0..2usize {
                            let grid = w[base + 2 + g * 2 + half] as usize;
                            for j in 0..4usize {
                                let mag = f32::cast_from(lut[grid * 4 + j]);
                                let lane = half * 4 + j;
                                let sign =
                                    select(((signs >> lane as u32) & 1) != 0, -1.0f32, 1.0f32);
                                let v = dl * mag * sign;
                                let at = b * 256 + g * 8 + lane;
                                sum += v * x[row * k + at];
                                if comptime![grouped] && other != route {
                                    sum2 += v * x[second * k + at];
                                }
                            }
                        }
                    }
                }
            } else {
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
                        let at = b * 256 + g * 8 + j;
                        sum += v * x[row * k + at];
                        if comptime![grouped] && other != route {
                            sum2 += v * x[second * k + at];
                        }
                    }
                }
            }
        }
        y[out] = sum;
        if comptime![grouped] && other != route {
            y[other * n + col] = sum2;
        }
    }
}

#[cube(no_debug_symbols)]
fn dense(
    x: &[f32],
    y: &mut [f32],
    w: &[u8],
    rows: &[u32],
    #[comptime] q5: bool,
    #[comptime] batch: bool,
) {
    let col = ABSOLUTE_POS_X as usize;
    let stride = comptime![if q5 { 176usize } else { 210usize }];
    let width = comptime![if q5 { 12288usize } else { 248320usize }];
    let count = comptime![if batch { 16usize } else { 1usize }];
    let mut sums = Array::<f32>::new(count);
    #[unroll]
    for r in 0..count {
        sums[r] = 0.0f32;
    }
    for block in 0..8usize {
        let b = (col * 8 + block) * stride;
        if comptime![q5] {
            let d = scale(word(w, b));
            let dm = scale(word(w, b + 2));
            for g in 0..8usize {
                let a = u32::cast_from(w[b + 4 + g % 4]);
                let c = u32::cast_from(w[b + 8 + g % 4]);
                let tail = u32::cast_from(w[b + 12 + g % 4]);
                let sc = d * f32::cast_from(select(g < 4, a & 63, (tail & 15) | ((a >> 6) << 4)));
                let min = dm * f32::cast_from(select(g < 4, c & 63, (tail >> 4) | ((c >> 6) << 4)));
                for j in 0..32usize {
                    let lo = u32::cast_from(w[b + 48 + g / 2 * 32 + j]) >> ((g % 2) as u32 * 4);
                    let hi = (u32::cast_from(w[b + 16 + j]) >> g as u32) & 1;
                    let v = sc * f32::cast_from((lo & 15) | (hi << 4)) - min;
                    let i = block * 256 + g * 32 + j;
                    #[unroll]
                    for r in 0..count {
                        if comptime![!batch] || r < rows[0] as usize {
                            sums[r] += v * x[r * 2048 + i];
                        }
                    }
                }
            }
        } else {
            let d = scale(word(w, b + 208));
            for g in 0..16usize {
                let sc =
                    d * f32::cast_from(i32::cast_from(u32::cast_from(w[b + 192 + g]) ^ 128) - 128);
                for j in 0..16usize {
                    let i = g * 16 + j;
                    let lo =
                        u32::cast_from(w[b + i / 128 * 64 + i % 64]) >> ((i / 64 % 2) as u32 * 4);
                    let hi = u32::cast_from(w[b + 128 + i / 128 * 32 + i % 32])
                        >> ((i / 32 % 4) as u32 * 2);
                    let q = i32::cast_from((lo & 15) | ((hi & 3) << 4)) - 32;
                    let v = sc * f32::cast_from(q);
                    #[unroll]
                    for r in 0..count {
                        if comptime![!batch] || r < rows[0] as usize {
                            sums[r] += v * x[r * 2048 + block * 256 + i];
                        }
                    }
                }
            }
        }
    }
    #[unroll]
    for r in 0..count {
        if comptime![!batch] || r < rows[0] as usize {
            y[r * width + col] = sums[r];
        }
    }
}

pub fn definition(entry: &'static str) -> KernelDefinition {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(entry),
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
    if entry == "swiglu" {
        swiglu::expand(scope, &x, &mut y);
        return builder.build();
    }
    if matches!(entry, "project_q5" | "project_q5_batch" | "project_q6") {
        dense::expand(
            scope,
            &x,
            &mut y,
            &buffer!(u8, 2),
            &buffer!(u32, 3),
            entry.starts_with("project_q5"),
            entry.ends_with("_batch"),
        );
        return builder.build();
    }
    project::expand(
        scope,
        &x,
        &mut y,
        &buffer!(u32, 2),
        &buffer!(u8, 3),
        &buffer!(u8, 4),
        &buffer!(Atomic<u32>, 5),
        &buffer!(u32, 6),
        entry.ends_with("_iq2xs"),
        entry.ends_with("_iq3xxs"),
        entry.starts_with("grouped_"),
    );
    builder.build()
}
