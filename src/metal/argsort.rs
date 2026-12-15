use super::fp::order_key;
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// NaN sorts last either way; ties and NaNs keep column order.
#[cube(no_debug_symbols)]
fn before(src: &[f32], base: u64, a: u32, b: u32, descending: bool) -> bool {
    let x = src[(base + u64::cast_from(a)) as usize];
    let y = src[(base + u64::cast_from(b)) as usize];
    let xn = x.is_nan();
    let yn = y.is_nan();
    let xk = order_key(x);
    let yk = order_key(y);
    select(
        xn != yn,
        !xn,
        select(xn || xk == yk, a < b, select(descending, xk > yk, xk < yk)),
    )
}

// The column tie-break in before gives every thread a distinct destination, even for NaNs.
#[cube(no_debug_symbols)]
fn rank_columns(src: &[f32], dst: &mut [u32], d: &[u32]) {
    let width = d[0];
    let descending = d[1] != 0;
    let base = u64::cast_from(ABSOLUTE_POS_Y) * u64::cast_from(width);
    let column = ABSOLUTE_POS_X;
    let mut rank = 0u32;
    for i in 0..width {
        rank += u32::cast_from(before(src, base, i, column, descending));
    }
    dst[(base + u64::cast_from(rank)) as usize] = column;
}

#[cube(no_debug_symbols)]
fn bitonic(src: &[f32], dst: &mut [u32], d: &[u32]) {
    let width = d[0];
    let padded = d[2];
    let base = u64::cast_from(CUBE_POS_X) * u64::cast_from(width);
    let mut keys = Shared::<[i32]>::new_slice(1024usize);
    let mut columns = Shared::<[u32]>::new_slice(1024usize);
    let t = UNIT_POS;
    for half in 0..2u32 {
        let c = t + half * (padded / 2);
        // Padding shares the NaN key but has larger column indices than any real NaN.
        let mut key = 0x7fffffffi32;
        if c < width {
            let x = src[(base + u64::cast_from(c)) as usize];
            if !x.is_nan() {
                let k = order_key(x);
                key = select(d[1] != 0, -k, k);
            }
        }
        keys[c as usize] = key;
        columns[c as usize] = c;
    }
    sync_cube();
    let mut size = 2u32;
    while size <= padded {
        let mut stride = size / 2;
        while stride != 0 {
            let i = (t + (t & !(stride - 1))) as usize;
            let j = i + stride as usize;
            let (a, b) = (keys[i], keys[j]);
            let (x, y) = (columns[i], columns[j]);
            let swap = (a > b || (a == b && x > y)) != ((i as u32 & size) != 0);
            keys[i] = select(swap, b, a);
            keys[j] = select(swap, a, b);
            columns[i] = select(swap, y, x);
            columns[j] = select(swap, x, y);
            sync_cube();
            stride /= 2;
        }
        size *= 2;
    }
    for half in 0..2u32 {
        let c = t + half * (padded / 2);
        if c < width {
            dst[(base + u64::cast_from(c)) as usize] = columns[c as usize];
        }
    }
}

#[cube(no_debug_symbols)]
fn sift(src: &[f32], heap: &mut [u32], base: u64, start: u32, size: u32, descending: bool) {
    let mut root = start;
    let column = heap[(base + u64::cast_from(root)) as usize];
    let mut sifting = true;
    while sifting && root < size / 2 {
        let mut child = 2 * root + 1;
        if child + 1 < size
            && before(
                src,
                base,
                heap[(base + u64::cast_from(child)) as usize],
                heap[(base + u64::cast_from(child + 1)) as usize],
                descending,
            )
        {
            child += 1;
        }
        let next = heap[(base + u64::cast_from(child)) as usize];
        if before(src, base, column, next, descending) {
            heap[(base + u64::cast_from(root)) as usize] = next;
            root = child;
        } else {
            sifting = false;
        }
    }
    heap[(base + u64::cast_from(root)) as usize] = column;
}

// The stock `argsort_rows`: one thread heap-sorts the column indices of its row of d[0], descending by d[1].
#[cube(no_debug_symbols)]
fn argsort(src: &[f32], heap: &mut [u32], d: &[u32]) {
    let width = d[0];
    let descending = d[1] != 0;
    let base = u64::cast_from(ABSOLUTE_POS_X) * u64::cast_from(width);
    for i in 0..width {
        heap[(base + u64::cast_from(i)) as usize] = i;
    }
    let mut i = width / 2;
    while i > 0 {
        sift(src, heap, base, i - 1, width, descending);
        i -= 1;
    }
    let mut size = width;
    while size > 1 {
        let last = heap[(base + u64::cast_from(size - 1)) as usize];
        heap[(base + u64::cast_from(size - 1)) as usize] = heap[base as usize];
        heap[base as usize] = last;
        sift(src, heap, base, 0, size - 1, descending);
        size -= 1;
    }
}

#[derive(Clone, Copy)]
pub(super) enum Sort {
    Rank,
    Bitonic,
    Heap,
}

pub(super) fn source(sort: Sort) -> Result<CString> {
    let threads = if matches!(sort, Sort::Bitonic) {
        512
    } else {
        32
    };
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(threads).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("argsort_rows"),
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
    let src = buffer!(f32, 0);
    let mut dst = buffer!(u32, 1);
    let dims = buffer!(u32, 2);
    match sort {
        Sort::Rank => rank_columns::expand(scope, &src, &mut dst, &dims),
        Sort::Bitonic => bitonic::expand(scope, &src, &mut dst, &dims),
        Sort::Heap => argsort::expand(scope, &src, &mut dst, &dims),
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal argsort"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal argsort source"))
}
