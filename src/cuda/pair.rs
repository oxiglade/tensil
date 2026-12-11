use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;

// The stock `gated32`: 32 rows of 1536 against BF16 gate and up weights of 8960 outputs. Each block of
// 256 takes 64 outputs, threads 0-127 for the gate and 128-255 for the up, each holding 4x4 sums built
// by explicit FMAs in ascending K over 32-wide slabs staged in shared memory. The gate half hands its sums
// over through shared memory and the up half writes SiLU(gate) * up.
#[cube(no_debug_symbols)]
fn gated32(x: &[f32], gate: &[u16], up: &[u16], y: &mut [f32]) {
    let mut a = Shared::<[f32]>::new_slice(32 * 33usize);
    let mut w = Shared::<[f32]>::new_slice(2 * 32 * 65usize);
    let mut gates = Shared::<[f32]>::new_slice(128 * 16usize);
    let t = UNIT_POS_X;
    let p = t >> 7;
    let l = t & 127;
    let col = 64 * CUBE_POS_X;
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for e in 0..16u32 {
        acc[e as usize] = 0.0f32;
    }
    let mut k = 0u32;
    while k < 1536 {
        let mut s = t;
        while s < 1024 {
            a[((s & 31) * 33 + (s >> 5)) as usize] = x[((s >> 5) * 1536 + k + (s & 31)) as usize];
            s += 256;
        }
        let mut s = l;
        while s < 2048 {
            let at = ((col + (s >> 5)) * 1536 + k + (s & 31)) as usize;
            let bits = if p == 0 { gate[at] } else { up[at] };
            w[((p * 32 + (s & 31)) * 65 + (s >> 5)) as usize] =
                f32::reinterpret(u32::cast_from(bits) << 16);
            s += 128;
        }
        sync_cube();
        #[unroll]
        for q in 0..32u32 {
            #[unroll]
            for i in 0..4u32 {
                #[unroll]
                for j in 0..4u32 {
                    let e = (i * 4 + j) as usize;
                    acc[e] = fma(
                        a[(q * 33 + (l >> 4) + 8 * i) as usize],
                        w[((p * 32 + q) * 65 + (l & 15) + 16 * j) as usize],
                        acc[e],
                    );
                }
            }
        }
        sync_cube();
        k += 32;
    }
    if p == 0 {
        #[unroll]
        for e in 0..16u32 {
            gates[(l * 16 + e) as usize] = acc[e as usize];
        }
    }
    sync_cube();
    if p != 0 {
        #[unroll]
        for i in 0..4u32 {
            #[unroll]
            for j in 0..4u32 {
                let g = gates[(l * 16 + i * 4 + j) as usize];
                let e = f32::exp(-f32::abs(g));
                let one = 1.0f32;
                y[(((l >> 4) + 8 * i) * 8960 + col + (l & 15) + 16 * j) as usize] =
                    (g * (select(g < 0.0, e, one) / (one + e))) * acc[(i * 4 + j) as usize];
            }
        }
    }
}

// The stock `actmul`: SiLU(g) * u over four values per thread. Each block of 64 takes 256 values, so a
// launch of 35 blocks per row covers 8960 outputs exactly and needs no bound.
#[cube(no_debug_symbols)]
fn actmul(g: &[f32], u: &[f32], y: &mut [f32]) {
    let i = (CUBE_POS_X * 64 + UNIT_POS_X) * 4;
    #[unroll]
    for k in 0..4u32 {
        let at = (i + k) as usize;
        let a = g[at];
        let e = f32::exp(-f32::abs(a));
        let one = 1.0f32;
        y[at] = (a * (select(a < 0.0, e, one) / (one + e))) * u[at];
    }
}

pub(super) const ACT_THREADS: u32 = 64;

pub(super) fn act_source() -> Result<CString> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(ACT_THREADS).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("actmul"),
    );
    let s = &b.scope;
    let view = |slot| {
        slice::from_raw_parts::<f32>(
            s,
            s.global(slot, None, f32::__expand_as_type(s)),
            0usize.into_expand(s),
            usize::MAX.into_expand(s),
        )
    };
    let (g, u, mut y) = (view(0), view(1), view(2));
    actmul::expand(s, &g, &u, &mut y);
    let kernel = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA actmul"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid CUDA actmul source"))
}

// The text and its dynamic shared memory bytes, which the launch must pass.
pub(super) fn source() -> Result<(CString, u32)> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(256).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("gated32"),
    );
    let s = &b.scope;
    macro_rules! view {
        ($ty:ty, $slot:literal) => {
            slice::from_raw_parts::<$ty>(
                s,
                s.global($slot, None, <$ty>::__expand_as_type(s)),
                0usize.into_expand(s),
                usize::MAX.into_expand(s),
            )
        };
    }
    let (x, gate, up, mut y) = (view!(f32, 0), view!(u16, 1), view!(u16, 2), view!(f32, 3));
    gated32::expand(s, &x, &gate, &up, &mut y);
    let kernel = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA gated32"))?;
    let shared = kernel.shared_memory_size as u32;
    let source =
        CString::new(kernel.source).map_err(|_| Error::Invalid("invalid CUDA gated32 source"))?;
    Ok((source, shared))
}

#[cfg(test)]
thread_local!(static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

// The BF16 gate and up product with SiLU, generated against stock in the same process, bit for bit:
// `gated32` at 32 rows, and the projections then `actmul` at other row counts.
#[cfg(test)]
#[test]
fn act_lowers_to_the_checked_in_source() -> Result<()> {
    crate::broadcast_binary::assert_source(
        &act_source()?,
        include_str!("../../tests/generated/actmul.cu"),
    );
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_gated32_matches_the_stock_kernel() -> Result<()> {
    use super::gated::STOCK_PAIR;
    use crate::{Device, Input, Linear, Outputs, Tensor};
    let device = Device::Cuda;
    let mut ws = device.workspace()?;
    let sample = |i: usize| ((i * 2654435761 % 4093) as f32 - 2046.) / 1536.;
    // Weights span small and large magnitudes, with one BF16 subnormal and one infinity in the up half.
    let bf16 = |seed: usize, special: bool| {
        Linear::dense_bf16(
            [8960, 1536],
            (0..8960 * 1536)
                .map(|i| match i {
                    7 if special => 0x0001,
                    6_297_609 if special => 0x7f80,
                    _ => ((sample(i + seed) * [1e-3, 1., 40.][i % 3]).to_bits() >> 16) as u16,
                })
                .collect(),
        )
    };
    let (gate, up) = (bf16(3, false)?, bf16(11, true)?);
    let x = Input::new((crate::Dim::dynamic(1..=64)?, 1536))?;
    let prepare = |stock: bool, ws: &mut _| -> Result<_> {
        STOCK_PAIR.set(stock);
        let before = LOWERED.get();
        let xt = Tensor::input(&x);
        let g = xt.project(&gate)?.silu();
        let mut outputs = Outputs::new();
        let y = outputs.request(&g.mul(&xt.project(&up)?)?);
        let plan = outputs.prepare(ws);
        STOCK_PAIR.set(false);
        Ok((plan?, y, LOWERED.get() - before))
    };
    let (stock, stock_y, lowered) = prepare(true, &mut ws)?;
    assert_eq!(lowered, 0);
    let (generated, y, lowered) = prepare(false, &mut ws)?;
    assert_eq!(lowered, 2);
    let mut input = x.reserve(device)?;
    let (mut want, mut got) = (stock_y.reserve(device)?, y.reserve(device)?);
    for (rows, scale) in [
        (32, 1.),
        (32, 1e-20),
        (32, 3e15),
        (7, 1.),
        (1, 3e15),
        (64, 1e-20),
    ] {
        input.fill([rows, 1536], |i| sample(i * 7 + 1) * scale)?;
        want.poison(0xa5)?;
        got.poison(0x5a)?;
        stock.run(&mut ws, [x.bind(&input)], [stock_y.bind(&mut want)])?;
        generated.run(&mut ws, [x.bind(&input)], [y.bind(&mut got)])?;
        let (want, got) = (want.read()?, got.read()?);
        assert_eq!(got.len(), rows * 8960);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{rows} rows, scale {scale:e}, [{i}]"
            );
        }
    }
    Ok(())
}
