use super::scan::RMS_WIDTH as WIDTH;
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::CString;

// The stock `treerms`: one block of 256 per row, each thread summing squares in f64 at j = t, t + 256, ...,
// a shuffle-down tree over each warp and then over the eight warp sums, and every element divided in f64.
#[cube(no_debug_symbols)]
fn treerms(x: &[f32], y: &mut [f32], #[comptime] eps: u32) {
    let t = UNIT_POS_X;
    let base = CUBE_POS_X * WIDTH;
    let mut sh = Shared::<[f64]>::new_slice(8usize);
    let mut p = 0.0f64;
    let mut j = t;
    while j < WIDTH {
        let v = f64::cast_from(x[(base + j) as usize]);
        p += v * v;
        j += 256;
    }
    let mut d = 16u32;
    while d > 0 {
        p += plane_shuffle_down(p, d);
        d /= 2;
    }
    if t & 31 == 0 {
        sh[(t / 32) as usize] = p;
    }
    sync_cube();
    if t < 32 {
        p = select(t < 8, sh[(t % 8) as usize], 0.0f64);
        let mut d = 4u32;
        while d > 0 {
            p += plane_shuffle_down(p, d);
            d /= 2;
        }
        if t == 0 {
            sh[0] = f64::sqrt(p / f64::cast_from(WIDTH) + f64::cast_from(f32::reinterpret(eps)));
        }
    }
    sync_cube();
    let den = sh[0];
    let mut j = t;
    while j < WIDTH {
        let at = (base + j) as usize;
        y[at] = f32::cast_from(f64::cast_from(x[at]) / den);
        j += 256;
    }
}

// The text and its dynamic shared memory bytes, which the launch must pass.
pub(super) fn source(eps: f32) -> Result<(CString, u32)> {
    let b = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(256).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("treerms"),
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
    let (x, mut y) = (view!(f32, 0), view!(f32, 1));
    treerms::expand(s, &x, &mut y, eps.to_bits());
    let kernel = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA RMSNorm"))?;
    let shared = kernel.shared_memory_size as u32;
    let source =
        CString::new(kernel.source).map_err(|_| Error::Invalid("invalid CUDA RMSNorm source"))?;
    Ok((source, shared))
}

#[cfg(test)]
thread_local!(pub(super) static TREE_SHARED: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) });

#[cfg(test)]
#[test]
fn lowers_to_the_checked_in_source() -> Result<()> {
    let (source, shared) = source(1e-6)?;
    crate::broadcast_binary::assert_source(
        &source,
        include_str!("../../tests/generated/rms-1536.cu"),
    );
    assert_eq!(shared, 64);
    Ok(())
}

// 1536-wide RMSNorm, generated against stock `treerms` in the same process, bit for bit.
#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_rms_matches_the_stock_kernel() -> Result<()> {
    use super::scan::STOCK_SCAN;
    use crate::{Device, Dim, Input, Norm, Outputs, RowInput, RowProgram, Tensor};
    let device = Device::Cuda;
    let mut ws = device.workspace()?;
    let sample = |i: usize| ((i * 2654435761 % 4093) as f32 - 2046.) / 1536.;
    // Each row is one kind: ordinary values, all zeros, huge, subnormal, mixed scales, one inf, one NaN,
    // and values whose squares underflow f32.
    let value = |i: usize, width: usize| {
        let (row, col) = (i / width, i % width);
        let v = sample(i + row);
        match row % 8 {
            0 => v,
            1 => 0.,
            2 => v * 3e37,
            3 => f32::from_bits((i as u32).wrapping_mul(2654435761) % 0x00800000),
            4 => v * [1e-30, 1., 1e30][col % 3],
            5 => [v, f32::INFINITY][usize::from(col == 700)],
            6 => [v, f32::NAN][usize::from(col == 3)],
            _ => v * 1e-24,
        }
    };
    let fixed = &[(1, 1536), (9, 1536), (512, 1536)][..];
    for (eps, columns, runs) in [
        (1e-6, 1536.into(), fixed),
        (1e-40, 1536.into(), fixed),
        (
            1e-6,
            Dim::dynamic(1535..=1537)?,
            &[(9, 1535), (9, 1536), (9, 1537)],
        ),
    ] {
        let x = Input::new((Dim::dynamic(1..=512)?, columns))?;
        let prepare = |stock: bool, ws: &mut _| -> Result<_> {
            STOCK_SCAN.set(stock);
            let mut outputs = Outputs::new();
            let y = outputs.request(&Tensor::input(&x).rms_norm(1, eps)?);
            let plan = outputs.prepare(ws);
            STOCK_SCAN.set(false);
            Ok((plan?, y))
        };
        let (stock, stock_y) = prepare(true, &mut ws)?;
        let (generated, y) = prepare(false, &mut ws)?;
        let mut input = x.reserve(device)?;
        let (mut want, mut got) = (stock_y.reserve(device)?, y.reserve(device)?);
        for &(rows, width) in runs {
            input.fill([rows, width], |i| value(i, width))?;
            want.poison(0xa5)?;
            got.poison(0x5a)?;
            stock.run(&mut ws, [x.bind(&input)], [stock_y.bind(&mut want)])?;
            assert_eq!(TREE_SHARED.take(), (width == 1536).then_some(0));
            generated.run(&mut ws, [x.bind(&input)], [y.bind(&mut got)])?;
            assert_eq!(TREE_SHARED.take(), (width == 1536).then_some(64));
            let (want, got) = (want.read()?, got.read()?);
            assert_eq!(got.len(), rows * width);
            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "eps {eps:e}, {rows}x{width}, [{i}]"
                );
            }
        }
    }

    let x = Input::new((1, 1536))?;
    let mut input = x.reserve(device)?;
    input.fill([1, 1536], sample)?;
    let mut outputs = Outputs::new();
    let y = outputs.request(&Tensor::input(&x).layer_norm(1, 1e-6)?);
    let mut out = y.reserve(device)?;
    outputs
        .prepare(&mut ws)?
        .run(&mut ws, [x.bind(&input)], [y.bind(&mut out)])?;
    assert_eq!(TREE_SHARED.take(), None);

    let mut input = device.reserve_io(1536)?;
    input.fill(1536, sample)?;
    let mut out = device.reserve_io(1536)?;
    RowProgram::new(&RowInput::matrix(1..=1, 1536)?)?
        .normalize(Norm::Rms, 768, 1e-6)?
        .prepare(&mut ws, 0)?
        .run_into(&mut ws, &input, &mut out)?;
    assert_eq!(TREE_SHARED.take(), None);
    Ok(())
}
