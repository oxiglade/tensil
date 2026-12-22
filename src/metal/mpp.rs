use super::{fp::multiply, gate::gated};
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
use half::{bf16, f16};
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

// The 32 by 32 tile at column block `gx` of a · wᵀ over `k`: a row-major from element `at`, w BF16 rows of
// `k`, written to `dst` rows `stride` apart. The tile accumulates onto -0, which adds nothing to any sum;
// CubeCL prints a -0.0 literal as +0, so it is spelled as bits.
#[cube(no_debug_symbols)]
fn product<A: CubePrimitive>(
    a: &[A],
    at: u32,
    w: &[bf16],
    gx: u32,
    dst: &mut [f32],
    stride: u32,
    #[comptime] k: u32,
) {
    let lhs = cmma::MatrixView::new(
        a.slice(at as usize, (at + 32 * k) as usize),
        k,
        MatrixLayout::RowMajor,
    );
    let rhs = cmma::MatrixView::new(
        w.slice((gx * 32 * k) as usize, ((gx + 1) * 32 * k) as usize),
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
    cmma::execute(&lhs, &rhs, &c, &c);
    cmma::store(dst, &c, stride, MatrixLayout::RowMajor);
}

// The stock `expand`: a 32 by 32 tile of x · wᵀ per threadgroup of four simdgroups, x FP32 rows of `k`,
// written over y.
#[cube(no_debug_symbols)]
fn expand(x: &[f32], w: &[bf16], y: &mut [f32], d: &[u32], #[comptime] k: u32) {
    let (m, n) = (d[0], d[2]);
    let (gx, gy) = (CUBE_POS_X, CUBE_POS_Y);
    let at = gy * 32 * n + gx * 32;
    product::<f32>(
        x,
        gy * 32 * k,
        w,
        gx,
        y.slice_mut(at as usize, (m * n) as usize),
        n,
        k,
    );
}

// Whether any of `rows` rows of the call was flagged by fp16x2_split, across the threadgroup's four
// simdgroups.
#[cube(no_debug_symbols)]
fn any_bad(bad: &[u32], rows: u32) -> bool {
    let mut part = Shared::<[u32]>::new_slice(4usize);
    let t = UNIT_POS;
    let mut b = 0u32;
    let mut i = t;
    while i < rows {
        b |= bad[i as usize];
        i += 128;
    }
    let any = plane_any(b != 0);
    if t.is_multiple_of(32) {
        part[(t / 32) as usize] = select(any, 1u32, 0u32);
    }
    sync_cube();
    (part[0] | part[1] | part[2] | part[3]) != 0
}

// The stock fp16x2_swiglu, with `gate_up`, or fp16x2_project: x's hi and lo FP16 planes, each row scaled
// by its exponent, against BF16 weights, run when no row of the call was flagged.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn fp16x2(
    planes: &[f16],
    exps: &[i32],
    gate: &[bf16],
    up: &[bf16],
    out: &mut [f32],
    d: &[u32],
    bad: &[u32],
    #[comptime] k: u32,
    #[comptime] gate_up: bool,
) {
    let (rows, n) = (d[0], d[2]);
    let (gx, gy) = (CUBE_POS_X, CUBE_POS_Y);
    if !any_bad(bad, rows) {
        let mut tiles =
            Shared::<[f32]>::new_slice(comptime![if gate_up { 4096usize } else { 2048usize }]);
        let (hi, lo) = (32 * gy * k, (rows + 32 * gy) * k);
        product::<f16>(
            planes,
            hi,
            gate,
            gx,
            tiles.slice_mut(0usize, 1024usize),
            32u32,
            k,
        );
        product::<f16>(
            planes,
            lo,
            gate,
            gx,
            tiles.slice_mut(1024usize, 2048usize),
            32u32,
            k,
        );
        if comptime![gate_up] {
            product::<f16>(
                planes,
                hi,
                up,
                gx,
                tiles.slice_mut(2048usize, 3072usize),
                32u32,
                k,
            );
            product::<f16>(
                planes,
                lo,
                up,
                gx,
                tiles.slice_mut(3072usize, 4096usize),
                32u32,
                k,
            );
        }
        sync_cube();
        let mut i = UNIT_POS;
        while i < 1024 {
            let r = 32 * gy + i / 32;
            let (e, f) = (exps[r as usize], exps[(rows + r) as usize]);
            let g = tiles[i as usize].ldexp(e) + tiles[(i + 1024) as usize].ldexp(f);
            let at = (r * n + 32 * gx + i % 32) as usize;
            if comptime![gate_up] {
                let u = tiles[(i + 2048) as usize].ldexp(e) + tiles[(i + 3072) as usize].ldexp(f);
                out[at] = multiply(gated(g, g), u);
            } else {
                out[at] = g;
            }
            i += 128;
        }
    }
}

// SiLU of x · gateᵀ times x · upᵀ for the threadgroup's 32 by 32 tile, x FP32 rows of `k`, into out rows
// `n` apart, pairing the two products by tile coordinates as the stock strict_swiglu does.
#[cube(no_debug_symbols)]
fn swiglu(x: &[f32], gate: &[bf16], up: &[bf16], out: &mut [f32], n: u32, #[comptime] k: u32) {
    let (gx, gy) = (CUBE_POS_X, CUBE_POS_Y);
    let mut tiles = Shared::<[f32]>::new_slice(2048usize);
    let at = 32 * gy * k;
    product::<f32>(
        x,
        at,
        gate,
        gx,
        tiles.slice_mut(0usize, 1024usize),
        32u32,
        k,
    );
    product::<f32>(
        x,
        at,
        up,
        gx,
        tiles.slice_mut(1024usize, 2048usize),
        32u32,
        k,
    );
    sync_cube();
    let mut i = UNIT_POS;
    while i < 1024 {
        let g = tiles[i as usize];
        out[((32 * gy + i / 32) * n + 32 * gx + i % 32) as usize] =
            multiply(gated(g, g), tiles[(i + 1024) as usize]);
        i += 128;
    }
}

#[cube(no_debug_symbols)]
fn strict(x: &[f32], gate: &[bf16], up: &[bf16], out: &mut [f32]) {
    swiglu(x, gate, up, out, 8960u32, 1536u32);
}

#[cube(no_debug_symbols)]
fn copy(src: &[u32], dst: &mut [u32]) {
    dst[ABSOLUTE_POS_X as usize] = src[ABSOLUTE_POS_X as usize];
}

// The stock fp16x2_swiglu_default, with `gate_up`, or fp16x2_project_default: FP32 x against the BF16
// weights, run only when a row of the call was flagged, counting the call in `fallbacks`.
#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn fallback(
    x: &[f32],
    bad: &[u32],
    gate: &[bf16],
    up: &[bf16],
    out: &mut [f32],
    d: &[u32],
    fallbacks: &[Atomic<u32>],
    #[comptime] k: u32,
    #[comptime] gate_up: bool,
) {
    let (rows, n) = (d[0], d[2]);
    let (gx, gy) = (CUBE_POS_X, CUBE_POS_Y);
    if any_bad(bad, rows) {
        if UNIT_POS == 0 && gx == 0 && gy == 0 {
            fallbacks[0].fetch_add(1u32);
        }
        if comptime![gate_up] {
            swiglu(x, gate, up, out, n, k);
        } else {
            let at = 32 * gy * n + 32 * gx;
            product::<f32>(
                x,
                32 * gy * k,
                gate,
                gx,
                out.slice_mut(at as usize, (rows * n) as usize),
                n,
                k,
            );
        }
    }
}

// The fp16x2 kernel `kind`: 0 fp16x2_swiglu, 1 fp16x2_project, 2 fp16x2_swiglu_default and 3
// fp16x2_project_default, the SwiGLU over 1536 inputs and the projection over 8960, as the stock encoders
// run them. Float contraction is off, as in the stock text.
#[cfg(tensil_cubecl)]
pub(super) fn fp16x2_source(kind: u32) -> Result<CString> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    let (name, k) = match kind {
        0 => ("fp16x2_swiglu", 1536),
        1 => ("fp16x2_project", 8960),
        2 => ("fp16x2_swiglu_default", 1536),
        3 => ("fp16x2_project_default", 8960),
        _ => return Err(Error::Unsupported("Metal fp16x2 kernel")),
    };
    let mut builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(name),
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
    let weights = |global| {
        slice::from_raw_parts::<bf16>(
            scope,
            global,
            0usize.into_expand(scope),
            usize::MAX.into_expand(scope),
        )
    };
    let gw = scope.global(2, None, <bf16>::__expand_as_type(scope));
    let gate = weights(gw);
    let gate_up = kind.is_multiple_of(2);
    match kind {
        0 | 1 => {
            let (planes, exps) = (buffer!(f16, 0), buffer!(i32, 1));
            let (up, mut out, d, bad) = if gate_up {
                (
                    buffer!(bf16, 3),
                    buffer!(f32, 4),
                    buffer!(u32, 5),
                    buffer!(u32, 6),
                )
            } else {
                (
                    weights(gw),
                    buffer!(f32, 3),
                    buffer!(u32, 4),
                    buffer!(u32, 5),
                )
            };
            fp16x2::expand(
                scope, &planes, &exps, &gate, &up, &mut out, &d, &bad, k, gate_up,
            );
        }
        _ => {
            let (x, bad) = (buffer!(f32, 0), buffer!(u32, 1));
            let (up, mut out, d, fallbacks) = if gate_up {
                (
                    buffer!(bf16, 3),
                    buffer!(f32, 4),
                    buffer!(u32, 5),
                    buffer!(Atomic<u32>, 6),
                )
            } else {
                (
                    weights(gw),
                    buffer!(f32, 3),
                    buffer!(u32, 4),
                    buffer!(Atomic<u32>, 5),
                )
            };
            fallback::expand(
                scope, &x, &bad, &gate, &up, &mut out, &d, &fallbacks, k, gate_up,
            );
        }
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal fp16x2 kernel"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal fp16x2 source"))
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

// The stock strict_swiglu, the 512-row 1536-to-8960 SwiGLU into rows of 8960, or with `copy` its
// strict_swiglu_copy. Float contraction is off, as in the stock text.
#[cfg(tensil_cubecl)]
pub(super) fn strict_source(copy: bool) -> Result<CString> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    #[cfg(test)]
    if FAIL_LOWERING.get() {
        return Err(Error::Device("forced Metal MPP lowering failure"));
    }
    let mut builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(if copy {
            "strict_swiglu_copy"
        } else {
            "strict_swiglu"
        }),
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
    if copy {
        let (src, mut dst) = (buffer!(u32, 0), buffer!(u32, 1));
        copy::expand(scope, &src, &mut dst);
    } else {
        let (x, gate, up) = (buffer!(f32, 0), buffer!(bf16, 1), buffer!(bf16, 2));
        let mut out = buffer!(f32, 3);
        strict::expand(scope, &x, &gate, &up, &mut out);
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal strict SwiGLU"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal strict SwiGLU source"))
}

#[cube(no_debug_symbols)]
fn guard_reset(bad: &[Atomic<u32>]) {
    bad[0].store(0u32);
}

// The stock `mlp_decompose`: x into dims[3] BF16 planes whose sum is x exactly, flagging `bad` when a
// nonzero x has an exponent field outside [32, 245] or the planes leave a remainder.
#[cube(no_debug_symbols)]
// CubeCL cannot expand `RangeInclusive::contains`.
#[allow(clippy::manual_range_contains)]
fn decompose(input: &[u32], planes: &mut [bf16], dims: &[u32], bad: &[Atomic<u32>]) {
    let index = ABSOLUTE_POS_X;
    let plane = dims[0] * dims[1];
    let bits = input[index as usize];
    let magnitude = bits & 0x7fffffff;
    let exponent = magnitude >> 23;
    if magnitude != 0 && (exponent < 32 || exponent > 245) {
        bad[0].store(1u32);
    } else {
        let mut remaining = f32::reinterpret(bits);
        for i in 0..dims[3] {
            let rounded = bf16::cast_from(remaining);
            planes[(index + i * plane) as usize] = rounded;
            remaining -= f32::cast_from(rounded);
        }
        if u32::reinterpret(remaining) & 0x7fffffff != 0 {
            bad[0].store(1u32);
        }
    }
}

// The stock `mlp_local_three`: a 64 by 128 tile of each of three BF16 planes of x times the BF16 weights,
// 256 inputs per multiply, summed as (lo + mid) + hi, unless `bad` is set.
#[cube(no_debug_symbols)]
fn local_three(
    planes: &[bf16],
    weights: &[bf16],
    output: &mut [f32],
    dims: &[u32],
    bad: &[Atomic<u32>],
) {
    if bad[0].load() == 0 {
        let (rows, inputs, outputs) = (dims[0], dims[1], dims[2]);
        let plane = rows * inputs;
        let (row, col) = (CUBE_POS_Y * 64, CUBE_POS_X * 128);
        let hi = cmma::Matrix::<f32, Cube>::from_value(
            MatrixIdent::Accumulator,
            64usize,
            128usize,
            256usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let mid = cmma::Matrix::<f32, Cube>::from_value(
            MatrixIdent::Accumulator,
            64usize,
            128usize,
            256usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let lo = cmma::Matrix::<f32, Cube>::from_value(
            MatrixIdent::Accumulator,
            64usize,
            128usize,
            256usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let (all, wall) = ((3 * plane) as usize, (outputs * inputs) as usize);
        let mut k = 0u32;
        while k < inputs {
            let w = cmma::MatrixView::new(
                weights.slice((col * inputs + k) as usize, wall),
                inputs,
                MatrixLayout::ColMajor,
            );
            let at = row * inputs + k;
            let a = cmma::MatrixView::new(
                planes.slice(at as usize, all),
                inputs,
                MatrixLayout::RowMajor,
            );
            let b = cmma::MatrixView::new(
                planes.slice((plane + at) as usize, all),
                inputs,
                MatrixLayout::RowMajor,
            );
            let c = cmma::MatrixView::new(
                planes.slice((2 * plane + at) as usize, all),
                inputs,
                MatrixLayout::RowMajor,
            );
            cmma::execute(&a, &w, &hi, &hi);
            cmma::execute(&b, &w, &mid, &mid);
            cmma::execute(&c, &w, &lo, &lo);
            k += 256;
        }
        cmma::add(&lo, &mid, &lo);
        cmma::add(&lo, &hi, &lo);
        cmma::store(
            output.slice_mut((row * outputs + col) as usize, (rows * outputs) as usize),
            &lo,
            outputs,
            MatrixLayout::RowMajor,
        );
    }
}

// The stock `mlp_native_fallback`: the 512-row 1536-to-8960 projection of FP32 x, when `bad` is set.
#[cube(no_debug_symbols)]
fn native_fallback(x: &[f32], w: &[bf16], y: &mut [f32], bad: &[Atomic<u32>]) {
    if bad[0].load() != 0 {
        let (gx, gy) = (CUBE_POS_X, CUBE_POS_Y);
        let at = (32 * gy * 8960 + 32 * gx) as usize;
        product::<f32>(
            x,
            32 * gy * 1536,
            w,
            gx,
            y.slice_mut(at, 512 * 8960),
            8960u32,
            1536u32,
        );
    }
}

// The P512 limb kernel `kind`: 0 mlp_guard_reset, 1 mlp_decompose, 2 mlp_local_three, 3
// mlp_native_fallback. Float contraction stays as Metal compiles the stock text.
#[cfg(tensil_cubecl)]
pub(super) fn limb_source(kind: u32) -> Result<CString> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    #[cfg(test)]
    if FAIL_LOWERING.get() {
        return Err(Error::Device("forced Metal MPP lowering failure"));
    }
    let (name, threads) = match kind {
        0 => ("mlp_guard_reset", 256),
        1 => ("mlp_decompose", 256),
        2 => ("mlp_local_three", 256),
        3 => ("mlp_native_fallback", 128),
        _ => return Err(Error::Unsupported("Metal P512 limb kernel")),
    };
    let mut builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(threads).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_debug_info()
        .kernel_name(name),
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
    match kind {
        0 => guard_reset::expand(scope, &buffer!(Atomic<u32>, 0)),
        1 => {
            let (input, mut planes) = (buffer!(u32, 0), buffer!(bf16, 1));
            decompose::expand(
                scope,
                &input,
                &mut planes,
                &buffer!(u32, 2),
                &buffer!(Atomic<u32>, 3),
            )
        }
        2 => {
            let (planes, weights, mut output) =
                (buffer!(bf16, 0), buffer!(bf16, 1), buffer!(f32, 2));
            let (dims, bad) = (buffer!(u32, 3), buffer!(Atomic<u32>, 4));
            local_three::expand(scope, &planes, &weights, &mut output, &dims, &bad)
        }
        _ => {
            let (x, w, mut y) = (buffer!(f32, 0), buffer!(bf16, 1), buffer!(f32, 2));
            native_fallback::expand(scope, &x, &w, &mut y, &buffer!(Atomic<u32>, 3))
        }
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal P512 limb kernel"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal P512 limb source"))
}

#[cfg(test)]
thread_local!(pub(super) static FAIL_LOWERING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

#[cfg(test)]
thread_local!(pub(super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
