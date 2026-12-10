use super::BatchKernel;
use crate::{Error, Result};
use cubecl::ir::types::{PointerType, RuntimeArrayType};
use cubecl::ir::{AddressSpace, FuncOpExt};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;
use std::sync::{Arc, Mutex, Weak};

// Stock's by-value `struct Embedding { uint32_t width, vocab, format; }`.
#[derive(CubeType, Clone, Copy)]
#[repr(C)]
struct Dims {
    width: u32,
    vocab: u32,
    format: u32,
}

// The stock `embedding`: one thread per output element; out-of-range IDs write zero and set the status.
// Format 0 is f32, 1 BF16, 2..=8 signed integers with an f32 scale per row ahead of the codes, 9 MXFP4 and
// 10 NVFP4 with its 128-entry f32 scale table ahead of the codes.
// `(x + 7) / 8` is stock's arithmetic.
#[allow(clippy::too_many_arguments, clippy::manual_div_ceil)]
#[cube(no_debug_symbols)]
fn embed(
    ids: &[u32],
    w: &[u8],
    wf: &[f32],
    wh: &[u16],
    dst: &mut [f32],
    status: &[Atomic<u32>],
    s: Dims,
    count: u32,
) {
    let i = CUBE_POS_X * 128 + UNIT_POS_X;
    if i < count {
        let id = ids[(i / s.width) as usize];
        let col = i % s.width;
        if id >= s.vocab {
            if col == 0 {
                status[0].exchange(1u32);
            }
            dst[i as usize] = 0.0f32;
        } else {
            let k = u64::cast_from(id) * u64::cast_from(s.width) + u64::cast_from(col);
            if s.format == 0 {
                dst[i as usize] = wf[k as usize];
            } else if s.format == 1 {
                dst[i as usize] = f32::reinterpret(u32::cast_from(wh[k as usize]) << 16);
            } else if s.format <= 8 {
                let bits = s.format;
                let sign = 1u32 << (bits - 1);
                let stride = (u64::cast_from(s.width) * u64::cast_from(bits) + 7) / 8;
                let bit = u64::cast_from(col) * u64::cast_from(bits);
                let p = u64::cast_from(s.vocab) * 4 + u64::cast_from(id) * stride + bit / 8;
                let mut pair = u32::cast_from(w[p as usize]);
                if (bit % 8) + u64::cast_from(bits) > 8 {
                    pair |= u32::cast_from(w[(p + 1) as usize]) << 8;
                }
                let code = (pair >> u32::cast_from(bit % 8)) & (2 * sign - 1);
                dst[i as usize] =
                    f32::cast_from(i32::cast_from(code ^ sign) - i32::cast_from(sign))
                        * wf[id as usize];
            } else {
                let nv = s.format == 10;
                let codes = select(nv, 512u64, 0u64);
                let scales = codes + u64::cast_from(s.vocab) * u64::cast_from(s.width) / 2;
                let e = u32::cast_from(w[(scales + k / select(nv, 16u64, 32u64)) as usize]);
                let scale = if nv {
                    wf[e as usize]
                } else {
                    f32::reinterpret(e << 23)
                };
                let n = (u32::cast_from(w[(codes + k / 2) as usize])
                    >> u32::cast_from((k % 2) * 4))
                    & 15;
                let v = f32::cast_from((0xc8643210u32 >> (4 * (n & 7))) & 15) * 0.5f32;
                let signed = if (n & 8) != 0 { -v } else { v };
                dst[i as usize] = signed * scale;
            }
        }
    }
}

// Stock's six parameters (ids, w, dst, status, dims, count).
pub(super) fn source() -> Result<CString> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("embedding"),
    );
    let s = &b.scope;
    let from =
        |ptr| slice::from_raw_parts::<u8>(s, ptr, 0usize.into_expand(s), usize::MAX.into_expand(s));
    macro_rules! view {
        ($ty:ty, $ptr:expr) => {
            slice::from_raw_parts::<$ty>(s, $ptr, 0usize.into_expand(s), usize::MAX.into_expand(s))
        };
    }
    let ids = view!(u32, s.global(0, None, u32::__expand_as_type(s)));
    let raw = s.global(1, None, u8::__expand_as_type(s));
    let as_ptr = |elem| {
        let ctx = s.ctx_mut();
        let array = RuntimeArrayType::get(ctx, elem);
        PointerType::get(ctx, array.into(), AddressSpace::Global(1)).to_handle()
    };
    let wf = view!(
        f32,
        reinterpret_value(s, raw, as_ptr(f32::__expand_as_type(s)))
    );
    let wh = view!(
        u16,
        reinterpret_value(s, raw, as_ptr(u16::__expand_as_type(s)))
    );
    let w = from(raw);
    let mut dst = view!(f32, s.global(2, None, f32::__expand_as_type(s)));
    let status = view!(
        Atomic<u32>,
        s.global(3, None, Atomic::<u32>::__expand_as_type(s))
    );
    let dims = s
        .state()
        .entry_func
        .push_argument(s.ctx(), Dims::__expand_as_type(s));
    // Fields are read through a pointer, so the by-value argument is copied to a local first.
    let local = s.create_local_mut(Dims::__expand_as_type(s), None);
    s.register(&cubecl::ir::dialect::memory::StoreOp::new(
        s.ctx_mut(),
        local,
        s.kernel_arg(dims),
    ));
    let dims = <Dims as HostShareable>::__expand_runtime_place(s, local.into());
    let id = s
        .state()
        .entry_func
        .push_argument(s.ctx(), u32::__expand_as_type(s));
    let count: NativeExpand<u32> = s.kernel_arg(id).into();
    embed::expand(s, &ids, &w, &wf, &wh, &mut dst, &status, dims, count);
    let lowered = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA embedding"))?;
    CString::new(lowered.source).map_err(|_| Error::Invalid("invalid CUDA embedding source"))
}

#[cfg(test)]
thread_local!(pub(super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

#[cfg(test)]
thread_local!(pub(super) static STOCK_EMBEDDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

pub(super) fn stock() -> bool {
    #[cfg(test)]
    return STOCK_EMBEDDING.get();
    #[cfg(not(test))]
    false
}

// One module while any plan holds it; the text depends on nothing.
pub(super) fn load() -> Result<Arc<BatchKernel>> {
    static CACHE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    let mut cached = CACHE.lock().unwrap();
    if let Some(loaded) = cached.upgrade() {
        return Ok(loaded);
    }
    let loaded = super::nvrtc::load(&source()?, c"embedding")?;
    *cached = Arc::downgrade(&loaded);
    Ok(loaded)
}

// Every table format, generated against stock `embedding` in the same process, bit for bit, with widths
// no block divides, and an out-of-range ID that must fail with the checked index error.
#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_embedding_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, MxFp4, NvFp4, Outputs, PackedInt, Tensor};
    let device = Device::Cuda;
    let mut ws = device.workspace()?;
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
    let mut tables = vec![
        Linear::dense_bf16([35, 300], (0..10500).map(|i| hash(i, 1) as u16).collect())?,
        Linear::dense(
            [35, 300],
            (0..10500)
                .map(|i| f32::from_bits(hash(i, 2) & 0xbfff_ffff))
                .collect(),
        )?,
        MxFp4::from_parts(
            [35, 96],
            (0..1680).map(|i| hash(i, 3) as u8).collect(),
            (0..105).map(|i| 110 + (hash(i, 4) % 30) as u8).collect(),
        )?
        .into(),
        NvFp4::from_parts(
            [35, 96],
            (0..1680).map(|i| hash(i, 5) as u8).collect(),
            (0..210).map(|i| (hash(i, 6) % 127) as u8).collect(),
            0.37,
        )?
        .into(),
    ];
    for bits in 2u8..=8 {
        let stride = (37 * usize::from(bits)).div_ceil(8);
        tables.push(
            PackedInt::from_parts(
                [35, 37],
                bits,
                (0..35 * stride).map(|i| hash(i, 7) as u8).collect(),
                (0..35)
                    .map(|i| (1 + hash(i, 8) % 64) as f32 / 32.)
                    .collect(),
            )?
            .into(),
        );
    }
    let input = Input::new([Dim::dynamic(1..=5)?])?;
    let mut src = input.reserve(device)?;
    for table in &tables {
        let width = table.widths().0;
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_EMBEDDING.set(stock);
            let before = LOWERED.get();
            let mut outputs = Outputs::new();
            let rows = outputs.request(&Tensor::input(&input).embedding(table)?);
            let plan = outputs.prepare(&mut ws);
            STOCK_EMBEDDING.set(false);
            let plan = plan?;
            assert_eq!(LOWERED.get() - before, u32::from(!stock));
            let mut out = rows.reserve(device)?;
            let mut got = Vec::new();
            for ids in [&[34, 0, 17, 34, 1][..], &[5]] {
                src.fill([ids.len()], |i| ids[i])?;
                out.poison(if stock { 0xa5 } else { 0x5a })?;
                plan.run(&mut ws, [input.bind(&src)], [rows.bind(&mut out)])?;
                got.extend(out.read()?.iter().map(|v| v.to_bits()));
            }
            src.fill([3], |i| [2, 35, 4][i])?;
            assert_eq!(
                plan.run(&mut ws, [input.bind(&src)], [rows.bind(&mut out)]),
                Err(Error::Invalid("row index out of bounds")),
                "width {width}, stock {stock}"
            );
            runs.push(got);
        }
        assert_eq!(runs[0], runs[1], "width {width}");
    }
    Ok(())
}
