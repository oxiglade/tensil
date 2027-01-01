use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

#[cfg(all(test, tensil_cubecl))]
mod iq2;

const INPUTS: usize = 0;
const OUTPUTS: usize = 1;
const EXPERTS: usize = 2;
const ROUTES: usize = 3;
const ROUTE_STRIDE: usize = 4;
const ID_STRIDE: usize = 6;

// The FP4 E2M1 value of the low four bits, built from its bits.
#[cube(no_debug_symbols)]
fn e2m1(code: u32) -> f32 {
    let m = code & 7;
    let magnitude = select(
        m < 2,
        select(m == 1, 0x3f000000u32, 0u32),
        ((126 + (m >> 1)) << 23) | ((m & 1) << 22),
    );
    f32::reinterpret(magnitude | ((code & 8) << 28))
}

// The stock `project_indexed`: output p.x of route p.y in row p.z through the bank entry its ID selects,
// from FP32 or MXFP4 weights; a checked ID past the bank writes zero and raises the run's index error.
#[cube(no_debug_symbols)]
fn project<W: Numeric>(
    src: &[f32],
    dst: &mut [f32],
    ids: &[u32],
    weights: &[W],
    scales: &[u8],
    error: &[Atomic<u32>],
    s: &[u32],
    #[comptime] mx: bool,
    #[comptime] checked: bool,
) {
    let (inputs, outputs) = (s[INPUTS], s[OUTPUTS]);
    let route =
        u64::cast_from(ABSOLUTE_POS_Z) * u64::cast_from(s[ROUTES]) + u64::cast_from(ABSOLUTE_POS_Y);
    let out = (route * u64::cast_from(outputs) + u64::cast_from(ABSOLUTE_POS_X)) as usize;
    let expert = ids[(u64::cast_from(ABSOLUTE_POS_Z) * u64::cast_from(s[ID_STRIDE])
        + u64::cast_from(ABSOLUTE_POS_Y)) as usize];
    if comptime![checked] && expert >= s[EXPERTS] {
        error[0].store(1u32);
        dst[out] = f32::reinterpret(0u32);
    } else {
        let row = select(s[ROUTE_STRIDE] != 0, route, u64::cast_from(ABSOLUTE_POS_Z));
        let x = row * u64::cast_from(inputs);
        let weight = (u64::cast_from(expert) * u64::cast_from(outputs)
            + u64::cast_from(ABSOLUTE_POS_X))
            * u64::cast_from(inputs);
        let mut sum = f32::reinterpret(0u32);
        if comptime![mx] {
            let mut k = 0u32;
            while k < inputs {
                let block = (weight + u64::cast_from(k)) / 32;
                let scale = f32::reinterpret(u32::cast_from(scales[block as usize]) << 23);
                for j in 0..16u32 {
                    let pair = u32::cast_from(weights[(block * 16 + u64::cast_from(j)) as usize]);
                    let at = x + u64::cast_from(k + 2 * j);
                    sum += (e2m1(pair & 15) * scale) * src[at as usize];
                    sum += (e2m1(pair >> 4) * scale) * src[(at + 1) as usize];
                }
                k += 32;
            }
        } else {
            for k in 0..inputs {
                let at = u64::cast_from(k);
                sum += f32::cast_from(weights[(weight + at) as usize]) * src[(x + at) as usize];
            }
        }
        dst[out] = sum;
    }
}

pub(super) fn source(mx: bool, checked: bool) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("project_indexed"),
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
    let (src, ids, s) = (buffer!(f32, 0), buffer!(u32, 2), buffer!(u32, 6));
    let mut dst = buffer!(f32, 1);
    let (scales, error) = (buffer!(u8, 4), buffer!(Atomic<u32>, 5));
    macro_rules! project {
        ($ty:ty) => {
            project::expand::<$ty>(
                scope,
                &src,
                &mut dst,
                &ids,
                &buffer!($ty, 3),
                &scales,
                &error,
                &s,
                mx,
                checked,
            )
        };
    }
    if mx {
        project!(u8)
    } else {
        project!(f32)
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal indexed projection"))?;
    CString::new(kernel.source)
        .map_err(|_| Error::Invalid("invalid Metal indexed projection source"))
}
