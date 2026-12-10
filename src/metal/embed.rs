use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// An id past the vocabulary zeroes its row; its first column raises the run's index error.
#[cube(no_debug_symbols)]
fn known(ids: &[u32], dst: &mut [f32], status: &[Atomic<u32>], dims: &[u32]) -> bool {
    let i = ABSOLUTE_POS_X;
    let width = dims[0];
    let ok = ids[(i / width) as usize] < dims[1];
    if !ok {
        if i.is_multiple_of(width) {
            status[0].store(1u32);
        }
        dst[i as usize] = 0.0;
    }
    ok
}

#[cube(no_debug_symbols)]
fn dense(ids: &[u32], w: &[f32], dst: &mut [f32], status: &[Atomic<u32>], dims: &[u32]) {
    if known(ids, dst, status, dims) {
        let i = ABSOLUTE_POS_X;
        let width = dims[0];
        let k = u64::cast_from(ids[(i / width) as usize]) * u64::cast_from(width)
            + u64::cast_from(i % width);
        dst[i as usize] = w[k as usize];
    }
}

#[cube(no_debug_symbols)]
fn bf16(ids: &[u32], w: &[u16], dst: &mut [f32], status: &[Atomic<u32>], dims: &[u32]) {
    if known(ids, dst, status, dims) {
        let i = ABSOLUTE_POS_X;
        let width = dims[0];
        let k = u64::cast_from(ids[(i / width) as usize]) * u64::cast_from(width)
            + u64::cast_from(i % width);
        dst[i as usize] = f32::reinterpret(u32::cast_from(w[k as usize]) << 16);
    }
}

// Signed `bits`-wide codes packed along each row, one FP32 scale per row. 4-bit rows are interleaved
// in blocks of 32 ids so neighbouring ids share a byte column.
#[cube(no_debug_symbols)]
fn int(
    ids: &[u32],
    w: &[u8],
    dst: &mut [f32],
    status: &[Atomic<u32>],
    dims: &[u32],
    scales: &[f32],
    #[comptime] bits: u32,
) {
    if known(ids, dst, status, dims) {
        let i = ABSOLUTE_POS_X;
        let width = dims[0];
        let id = ids[(i / width) as usize];
        let col = i % width;
        let stride = (u64::cast_from(width) * u64::cast_from(bits)).div_ceil(8);
        let bit = u64::cast_from(col) * u64::cast_from(bits);
        let sign = 1u32 << (bits - 1);
        let at = if comptime![bits == 4] {
            let first = id & !31u32;
            let lanes = u32::min(32u32, dims[1] - first);
            u64::cast_from(first) * stride
                + u64::cast_from(col / 2) * u64::cast_from(lanes)
                + u64::cast_from(id - first)
        } else {
            u64::cast_from(id) * stride + bit / 8
        };
        let mut pair = u32::cast_from(w[at as usize]);
        if comptime![bits != 4] && bit % 8 + u64::cast_from(bits) > 8 {
            pair |= u32::cast_from(w[(at + 1) as usize]) << 8;
        }
        let code = (pair >> u32::cast_from(bit % 8)) & (2 * sign - 1);
        let value = i32::cast_from(code ^ sign) - i32::cast_from(sign);
        dst[i as usize] = f32::cast_from(value) * scales[id as usize];
    }
}

// MXFP4 (`nv` false) and NVFP4 blocks: E2M1 codes two per byte, with an E8M0 scale per 32 values or
// an FP8 scale index into `table` per 16.
#[cube(no_debug_symbols)]
fn fp4(
    ids: &[u32],
    w: &[u8],
    dst: &mut [f32],
    status: &[Atomic<u32>],
    dims: &[u32],
    scales: &[u8],
    table: &[f32],
    #[comptime] nv: bool,
) {
    if known(ids, dst, status, dims) {
        let i = ABSOLUTE_POS_X;
        let width = dims[0];
        let k = u64::cast_from(ids[(i / width) as usize]) * u64::cast_from(width)
            + u64::cast_from(i % width);
        let e = u32::cast_from(scales[(k / comptime![if nv { 16u64 } else { 32u64 }]) as usize]);
        let scale = if comptime![nv] {
            table[e as usize]
        } else {
            f32::reinterpret(e << 23)
        };
        let n = (u32::cast_from(w[(k / 2) as usize]) >> u32::cast_from(4 * (k % 2))) & 15;
        let v = f32::cast_from((0xc8643210u32 >> (4 * (n & 7))) & 15) * 0.5;
        dst[i as usize] = select(n & 8 != 0, -v, v) * scale;
    }
}

// The stock `embedding` for one weight format, with the same buffer slots.
pub(super) fn source(format: u32) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("embedding"),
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
    let ids = buffer!(u32, 0);
    let mut dst = buffer!(f32, 2);
    let status = buffer!(Atomic<u32>, 3);
    let dims = buffer!(u32, 4);
    match format {
        0 => dense::expand(scope, &ids, &buffer!(f32, 1), &mut dst, &status, &dims),
        1 => bf16::expand(scope, &ids, &buffer!(u16, 1), &mut dst, &status, &dims),
        2..=8 => int::expand(
            scope,
            &ids,
            &buffer!(u8, 1),
            &mut dst,
            &status,
            &dims,
            &buffer!(f32, 5),
            format,
        ),
        9 | 10 => fp4::expand(
            scope,
            &ids,
            &buffer!(u8, 1),
            &mut dst,
            &status,
            &dims,
            &buffer!(u8, 5),
            &buffer!(f32, 6),
            format == 10,
        ),
        _ => return Err(Error::Unsupported("Metal embedding format")),
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal embedding"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal embedding source"))
}
