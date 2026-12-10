use super::fp::{maximum, minimum, multiply, order_key};
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// Words of IndexSpec: op, width, count, b, c, br, cr, size, start, step.
const WIDTH: usize = 1;
const COUNT: usize = 2;
const BR: usize = 5;
const CR: usize = 6;
const START: usize = 8;
const STEP: usize = 9;

#[cube(no_debug_symbols)]
fn at(base: u64, i: u32) -> usize {
    (base + u64::cast_from(i)) as usize
}

// Gather (0) or unchecked gather (14) of `size`-byte elements; an out-of-range column writes zero and
// raises the run's index error.
#[cube(no_debug_symbols)]
fn gather<E: Int>(
    src: &[E],
    dst: &mut [E],
    indices: &[u32],
    error: &[Atomic<u32>],
    s: &[u32],
    #[comptime] checked: bool,
) {
    let row = u64::cast_from(ABSOLUTE_POS_X);
    let width = s[WIDTH];
    let count = s[COUNT];
    let base = row * u64::cast_from(width);
    let out = row * u64::cast_from(count);
    let indices_base = row * u64::cast_from(s[BR]);
    for i in 0..count {
        let column = indices[at(indices_base, i)];
        let valid = !comptime![checked] || column < width;
        if valid {
            dst[at(out, i)] = src[at(base, column)];
        } else {
            error[0].store(1u32);
            dst[at(out, i)] = E::cast_from(0u32);
        }
    }
}

// Op 15: the last-wins largest masked column, or the first masked NaN; !0 when nothing is masked.
#[cube(no_debug_symbols)]
fn masked_argmax(src: &[f32], dst: &mut [u32], mask: &[u8], s: &[u32]) {
    let row = ABSOLUTE_POS_X;
    let width = s[WIDTH];
    let base = u64::cast_from(row) * u64::cast_from(width);
    let mut best = 0xffffffffu32;
    let mut i = 0u32;
    while i < width {
        let x = src[at(base, i)];
        if mask[at(base, i)] != 0 {
            if x.is_nan() {
                best = i;
                i = width;
            } else if best == 0xffffffff
                || order_key(x) > order_key(src[at(base, select(best == 0xffffffff, i, best))])
            {
                best = i;
            }
        }
        i += 1;
    }
    dst[row as usize] = best;
}

// Ops 6 and 7: the left or right insertion point of each query in a sorted row, NaN above everything.
#[cube(no_debug_symbols)]
fn search(src: &[f32], dst: &mut [u32], queries: &[f32], s: &[u32], #[comptime] right: bool) {
    let row = u64::cast_from(ABSOLUTE_POS_X);
    let width = s[WIDTH];
    let count = s[COUNT];
    let base = row * u64::cast_from(width);
    let queries_base = row * u64::cast_from(s[BR]);
    let out = row * u64::cast_from(count);
    for i in 0..count {
        let query = queries[at(queries_base, i)];
        let key = select(query.is_nan(), 0x7fffffffi32, order_key(query));
        let mut lo = 0u32;
        let mut hi = width;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let x = src[at(base, mid)];
            let other = select(x.is_nan(), 0x7fffffffi32, order_key(x));
            if other < key || (comptime![right] && other == key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        dst[at(out, i)] = lo;
    }
}

// Op 8: masked columns take the next update in turn while updates last.
#[cube(no_debug_symbols)]
fn masked_scatter(src: &[f32], dst: &mut [f32], mask: &[u8], updates: &[f32], s: &[u32]) {
    let row = u64::cast_from(ABSOLUTE_POS_X);
    let width = s[WIDTH];
    let count = s[COUNT];
    let base = row * u64::cast_from(width);
    let mask_base = row * u64::cast_from(s[BR]);
    let updates_base = row * u64::cast_from(s[CR]);
    let mut next = 0u32;
    for i in 0..width {
        if next < count && mask[at(mask_base, i)] != 0 {
            dst[at(base, i)] = updates[at(updates_base, next)];
            next += 1;
        } else {
            dst[at(base, i)] = src[at(base, i)];
        }
    }
}

// Ops 1 to 5 scatter at indexed columns, checked; 9 to 13 at start + i*step. Each copies the row first, then
// sets, adds, multiplies, takes the minimum or the maximum.
#[cube(no_debug_symbols)]
fn scatter(
    src: &[f32],
    dst: &mut [f32],
    indices: &[u32],
    updates: &[f32],
    error: &[Atomic<u32>],
    s: &[u32],
    #[comptime] op: u32,
) {
    let row = u64::cast_from(ABSOLUTE_POS_X);
    let width = s[WIDTH];
    let count = s[COUNT];
    let base = row * u64::cast_from(width);
    let indices_base = row * u64::cast_from(s[BR]);
    let updates_base = row * u64::cast_from(s[CR]);
    for i in 0..width {
        dst[at(base, i)] = src[at(base, i)];
    }
    let kind = comptime![if op >= 9 { op - 8 } else { op }];
    for i in 0..count {
        let column = if comptime![op >= 9] {
            s[START] + i * s[STEP]
        } else {
            indices[at(indices_base, i)]
        };
        if comptime![op <= 5] && column >= width {
            error[0].store(1u32);
        } else {
            let x = updates[at(updates_base, i)];
            let v = dst[at(base, column)];
            dst[at(base, column)] = if comptime![kind == 1] {
                x
            } else if comptime![kind == 2] {
                v + x
            } else if comptime![kind == 3] {
                multiply(v, x)
            } else if comptime![kind == 4] {
                minimum(v, x)
            } else {
                maximum(v, x)
            };
        }
    }
}

/// The stock `index_rows` for one operation; `size` is the gathered element's width in bytes.
pub(super) fn source(op: u32, size: u32) -> Result<CString> {
    if op > 15 || ((op == 0 || op == 14) && !matches!(size, 1 | 2 | 4)) {
        return Err(Error::Unsupported("Metal row indexing"));
    }
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("index_rows"),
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
    let s = buffer!(u32, 5);
    macro_rules! gather {
        ($ty:ty) => {{
            let mut dst = buffer!($ty, 1);
            let (src, indices) = (buffer!($ty, 0), buffer!(u32, 2));
            gather::expand::<$ty>(
                scope,
                &src,
                &mut dst,
                &indices,
                &buffer!(Atomic<u32>, 4),
                &s,
                op == 0,
            )
        }};
    }
    match op {
        0 | 14 => match size {
            1 => gather!(u8),
            2 => gather!(u16),
            _ => gather!(u32),
        },
        15 => {
            let mut dst = buffer!(u32, 1);
            masked_argmax::expand(scope, &buffer!(f32, 0), &mut dst, &buffer!(u8, 2), &s)
        }
        6 | 7 => {
            let mut dst = buffer!(u32, 1);
            search::expand(
                scope,
                &buffer!(f32, 0),
                &mut dst,
                &buffer!(f32, 2),
                &s,
                op == 7,
            )
        }
        8 => {
            let mut dst = buffer!(f32, 1);
            let (src, mask, updates) = (buffer!(f32, 0), buffer!(u8, 2), buffer!(f32, 3));
            masked_scatter::expand(scope, &src, &mut dst, &mask, &updates, &s)
        }
        _ => {
            let mut dst = buffer!(f32, 1);
            let (src, indices, updates) = (buffer!(f32, 0), buffer!(u32, 2), buffer!(f32, 3));
            scatter::expand(
                scope,
                &src,
                &mut dst,
                &indices,
                &updates,
                &buffer!(Atomic<u32>, 4),
                &s,
                op,
            )
        }
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal row indexing"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal row indexing source"))
}
