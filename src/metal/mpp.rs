use crate::{Error, Result};
use cubecl_core::{
    self as cubecl,
    cmma::{self, Cube, MatrixIdent, MatrixLayout},
    ir::{features::Features, DeviceIdentity, DeviceProperties, HardwareProperties},
    ir::{MemoryDeviceProperties, VectorSize},
    prelude::*,
    profile::TimingMethod,
    Compiler,
};
use cubecl_cpp::{metal::register_cube_mma_metal, shared::CppCompiler, target::Metal};
use half::bf16;
use std::{ffi::CString, sync::Arc};

// What the kernels' cube-scoped matrices need to lower to MPP `matmul2d` reading their operands in
// place: 32-lane simdgroups and Metal's cube MMA types. Only the compiler reads it.
fn properties() -> Arc<DeviceProperties> {
    let hardware = HardwareProperties {
        load_width: 128,
        vector_register_count: None,
        plane_size_min: 32,
        plane_size_max: 32,
        max_bindings: 31,
        max_shared_memory_size: 32768,
        max_cube_count: (u32::MAX, u32::MAX, u32::MAX),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 1024),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        num_cpu_cores: None,
        num_cpu_physical_cores: None,
        last_level_cache_size: None,
        max_vector_size: VectorSize::MAX,
        cube_mma_reserved_shared_memory: 0,
    };
    let mut props = DeviceProperties::new(
        Features::default(),
        MemoryDeviceProperties::new(u64::MAX, 256),
        hardware,
        TimingMethod::Device,
        DeviceIdentity::default(),
    );
    register_cube_mma_metal(&mut props);
    Arc::new(props)
}

// The stock `expand`: a 32 by 32 tile of x · wᵀ per threadgroup of four simdgroups, x FP32 rows of `k`
// and w BF16 rows of `k`, written over y. The tile accumulates onto -0, which adds nothing to any sum;
// CubeCL prints a -0.0 literal as +0, so it is spelled as bits.
#[cube(no_debug_symbols)]
fn expand(x: &[f32], w: &[bf16], y: &mut [f32], d: &[u32], #[comptime] k: u32) {
    let (m, n) = (d[0], d[2]);
    let (col, row) = (CUBE_POS_X * 32, CUBE_POS_Y * 32);
    let a = cmma::MatrixView::new(
        x.slice((row * k) as usize, (m * k) as usize),
        k,
        MatrixLayout::RowMajor,
    );
    let b = cmma::MatrixView::new(
        w.slice((col * k) as usize, (n * k) as usize),
        k,
        MatrixLayout::ColMajor,
    );
    let c = cmma::Matrix::<f32, Cube>::from_value(
        MatrixIdent::Accumulator,
        32usize,
        32usize,
        comptime![k as usize],
        MatrixLayout::Undefined,
        f32::reinterpret(0x80000000u32),
    );
    cmma::execute(&a, &b, &c, &c);
    cmma::store(
        y.slice_mut((row * n + col) as usize, (m * n) as usize),
        &c,
        n,
        MatrixLayout::RowMajor,
    );
}

// expand over `k` inputs.
pub(super) fn expand_source(k: u32) -> Result<CString> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    let mut builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_debug_info()
        .kernel_name("expand"),
    );
    builder.device_properties(properties());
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
    let (x, w, d) = (buffer!(f32, 0), buffer!(bf16, 2), buffer!(u32, 4));
    let mut y = buffer!(f32, 3);
    expand::expand(scope, &x, &w, &mut y, &d, k);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal expand"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal expand source"))
}

#[cfg(test)]
thread_local!(pub(super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
