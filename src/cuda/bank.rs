use super::*;
use crate::rows::BankSpec;

const BANK_PTX: &CStr = ptx(concat!(include_str!("bank.ptx"), "\0"));
static BANK_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

#[cfg(all(test, tensil_cubecl))]
thread_local!(static STOCK_BANK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

pub(crate) struct BankPlan {
    kernel: (Arc<BatchKernel>, u32),
    weights: Allocation,
    spec: BankSpec,
    packed: bool,
}

// SAFETY: The bank allocation is immutable after upload. Each workspace fences
// its stream before the borrow of the plan ends.
unsafe impl Sync for BankPlan {}

impl BankPlan {
    pub(crate) fn new(weights: &[Linear], spec: BankSpec) -> Result<Self> {
        let invalid = Error::Invalid("invalid CUDA indexed projection shape");
        let shape = (spec.inputs as usize, spec.outputs as usize);
        let first = weights.first().ok_or(invalid)?;
        if weights.len() != spec.experts as usize
            || weights.iter().any(|w| w.widths() != shape)
            || (spec.route_stride != 0 && spec.route_stride != spec.inputs)
            || (spec.id_stride != 0 && spec.id_stride != spec.routes)
        {
            return Err(invalid);
        }
        let packed = matches!(first.0.host, Weights::Mx(_));
        let mut bytes = 0usize;
        for weight in weights {
            let len = match &weight.0.host {
                Weights::Dense { data, .. } if !packed => size_of_val(data.as_slice()),
                Weights::Mx(w) if packed => {
                    if !w.0.scales.iter().all(|s| (2..=252).contains(s)) {
                        return Err(Error::Unsupported("CUDA requires MXFP4 scales in 2..=252"));
                    }
                    w.0.codes.len() + w.0.scales.len()
                }
                _ => {
                    return Err(Error::Unsupported(
                        "CUDA indexed projection requires a homogeneous FP32 or MXFP4 bank",
                    ));
                }
            };
            bytes = bytes.checked_add(len).ok_or(invalid)?;
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(bytes)
            .map_err(|_| Error::Device("CUDA indexed projection host staging allocation"))?;
        for weight in weights {
            match &weight.0.host {
                Weights::Dense { data, .. } => {
                    let data = data.as_slice();
                    // SAFETY: All bytes of the contiguous FP32 slice are initialized.
                    payload.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(data.as_ptr().cast(), size_of_val(data))
                    });
                }
                Weights::Mx(w) => {
                    payload.extend_from_slice(&w.0.codes);
                    payload.extend_from_slice(&w.0.scales);
                }
                _ => unreachable!(),
            }
        }
        #[cfg(all(test, tensil_cubecl))]
        let stock = STOCK_BANK.get();
        // BANK r3 timed these two checked MXFP4 layouts at 1 and 32 rows. The plan covers all row counts.
        #[cfg(all(not(test), tensil_cubecl))]
        let stock = !(select::OPT_IN
            && packed
            && matches!(
                spec,
                BankSpec {
                    inputs: 2880,
                    experts: 32,
                    routes: 4,
                    id_stride: 4,
                    checked: 1,
                    ..
                }
            )
            && matches!((spec.outputs, spec.route_stride), (5760, 0) | (2880, 2880))
            && Context::retain()?.is_sm61()?);
        let kernel = match () {
            #[cfg(tensil_cubecl)]
            () if !stock => {
                let threads = generated::threads(spec.outputs);
                let source = generated::source(spec, packed, threads)?;
                (super::nvrtc::load(&source, c"indexed_projection")?, threads)
            }
            () => (
                BatchKernel::get(&BANK_KERNEL, BANK_PTX, c"indexed_projection")?,
                128,
            ),
        };
        let weights = Allocation::new(payload.len())?;
        weights.upload(&payload)?;
        Ok(Self {
            kernel,
            weights,
            spec,
            packed,
        })
    }

    // Requires the workspace context current and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue<'a>(
        &self,
        ws: &Workspace,
        input: &Allocation,
        output: &mut Allocation,
        rows: u32,
        resolve: impl Fn(u32) -> Option<&'a Allocation>,
        status: DevPtr,
    ) -> Result<()> {
        let spec = self.spec;
        let shape = Error::Invalid("unsupported CUDA indexed projection shape");
        let vectors = rows.checked_mul(spec.routes).ok_or(shape)?;
        let mut count = vectors.checked_mul(spec.outputs).ok_or(shape)?;
        if count == 0 {
            return Ok(());
        }
        if spec.checked != 0 && status == 0 {
            return Err(Error::Invalid("CUDA index status not reserved"));
        }
        let ids = resolve(spec.ids).ok_or(Error::Invalid("missing CUDA indexed projection IDs"))?;
        let input_vectors = if spec.route_stride == 0 {
            rows
        } else {
            vectors
        };
        let id_count = if spec.id_stride == 0 {
            spec.routes
        } else {
            vectors
        };
        for (a, needed) in [
            (input, u64::from(input_vectors) * u64::from(spec.inputs)),
            (&*output, u64::from(count)),
            (ids, u64::from(id_count)),
        ] {
            if needed > (a.bytes / 4) as u64 {
                return Err(Error::Invalid("CUDA indexed projection exceeds allocation"));
            }
        }
        let mut pointers = [self.weights.ptr, input.ptr, output.ptr, ids.ptr, status];
        let [weights, x, y, ids, status] = pointers.each_mut().map(|v| ptr::from_mut(v).cast());
        let mut spec = spec;
        let mut packed = u32::from(self.packed);
        let mut params = [
            weights,
            x,
            y,
            ids,
            status,
            ptr::from_mut(&mut count).cast(),
            ptr::from_mut(&mut spec).cast(),
            ptr::from_mut(&mut packed).cast(),
        ];
        check(
            unsafe {
                (ws.context.api.launch)(
                    self.kernel.0.function,
                    count.div_ceil(self.kernel.1),
                    1,
                    1,
                    self.kernel.1,
                    1,
                    1,
                    0,
                    ws.stream,
                    params.as_mut_ptr(),
                    null_mut(),
                )
            },
            "cuLaunchKernel indexed projection",
        )
    }
}

#[cfg(tensil_cubecl)]
mod generated {
    use crate::rows::BankSpec;
    use crate::{Error, Result};
    use cubecl_core::{self as cubecl, prelude::*, Compiler};
    use cubecl_cpp::{shared::CppCompiler, target::Cuda};
    use std::ffi::CString;

    // mx::weight, but NVVM turns `code >= 8` on a high nibble into an s8 sign test that delays a code load.
    #[cube(no_debug_symbols)]
    fn weight(code: u32, scale: f32) -> f32 {
        let halves = (0xc8643210u32 >> ((code & 7) * 4)) & 15;
        let magnitude = f32::cast_from(halves) * 0.5;
        select((code & 8) != 0, -magnitude, magnitude) * scale
    }

    // The stock `indexed_projection` for one bank: output `channel` of route `route` through the bank entry its
    // ID selects, from FP32 weights or from MXFP4 codes followed by their scales; a checked ID past the bank
    // writes zero and raises the run's index status. The spec is baked in. When the block size divides
    // `outputs`, the launch covers exactly rows * routes * outputs threads and no thread needs a bound;
    // otherwise threads past the launch's `count` return, as in stock.
    #[cube(no_debug_symbols)]
    fn project<W: Numeric>(
        weights: &[W],
        input: &[f32],
        output: &mut [f32],
        ids: &[u32],
        status: &[Atomic<u32>],
        count: u32,
        #[comptime] s: [u32; 8],
        #[comptime] packed: bool,
        #[comptime] threads: u32,
    ) {
        let [inputs, outputs, experts, routes, route_stride, _, id_stride, checked] = s;
        let i = CUBE_POS_X * threads + UNIT_POS_X;
        if comptime![!outputs.is_multiple_of(threads)] && i >= count {
            terminate!();
        }
        let route = i / outputs;
        let channel = i % outputs;
        let token = route / routes;
        let slot = route % routes;
        let expert = ids
            [(u64::cast_from(token) * u64::cast_from(id_stride) + u64::cast_from(slot)) as usize];
        if comptime![checked != 0] && expert >= experts {
            if channel == 0 {
                status[0].store(1u32);
            }
            output[i as usize] = 0.0f32;
        } else {
            let row = if comptime![route_stride != 0] {
                route
            } else {
                token
            };
            let x = u64::cast_from(row) * u64::cast_from(inputs);
            let mut sum = 0.0f32;
            if comptime![packed] {
                let groups = comptime![inputs / 32];
                let scale_bytes = u64::cast_from(outputs) * u64::cast_from(groups);
                let bank = u64::cast_from(expert) * (scale_bytes * 17);
                let codes = bank + u64::cast_from(channel) * u64::cast_from(groups * 16);
                let scales =
                    bank + scale_bytes * 16 + u64::cast_from(channel) * u64::cast_from(groups);
                for g in 0..groups {
                    let scale = f32::reinterpret(
                        u32::cast_from(weights[(scales + u64::cast_from(g)) as usize]) << 23,
                    );
                    for k in 0..16u32 {
                        let pair =
                            u32::cast_from(weights[(codes + u64::cast_from(g * 16 + k)) as usize]);
                        let at = x + u64::cast_from(g * 32 + k * 2);
                        sum += weight(pair & 15, scale) * input[at as usize];
                        sum += weight(pair >> 4, scale) * input[(at + 1) as usize];
                    }
                }
            } else {
                let w = (u64::cast_from(expert) * u64::cast_from(outputs)
                    + u64::cast_from(channel))
                    * u64::cast_from(inputs);
                for k in 0..inputs {
                    let at = u64::cast_from(k);
                    sum += f32::cast_from(weights[(w + at) as usize]) * input[(x + at) as usize];
                }
            }
            output[i as usize] = sum;
        }
    }

    // The block size that divides `outputs`, so a launch of rows * routes * outputs / threads blocks is exact;
    // stock's 128 with a bound for an output count that 32 does not divide.
    pub(super) fn threads(outputs: u32) -> u32 {
        [128, 64, 32]
            .into_iter()
            .find(|&t| outputs.is_multiple_of(t))
            .unwrap_or(128)
    }

    pub(super) fn source(s: BankSpec, packed: bool, threads: u32) -> Result<CString> {
        #[cfg(test)]
        LOWERED.set(LOWERED.get() + 1);
        let b = KernelBuilder::new(
            KernelSettings::new(
                CubeDim::new_1d(threads).into(),
                ExecutionMode::Unchecked,
                AddressType::U64,
            )
            .no_contraction()
            .no_debug_info()
            .kernel_name("indexed_projection"),
        );
        let scope = &b.scope;
        // Every buffer but the status word binds as a peer buffer, which the CUDA backend emits without
        // __restrict__, so the loads are plain ld.global as in stock; restricted, NVRTC reads them through the
        // non-coherent cache.
        macro_rules! buffer {
            ($ty:ty, $slot:literal) => {
                buffer!(
                    $ty,
                    scope.global($slot, None, <$ty>::__expand_as_type(scope))
                )
            };
            ($ty:ty, peer $slot:literal) => {
                buffer!(
                    $ty,
                    scope.peer_global($slot, <$ty>::__expand_as_type(scope))
                )
            };
            ($ty:ty, $ptr:expr) => {
                slice::from_raw_parts::<$ty>(
                    scope,
                    $ptr,
                    0usize.into_expand(scope),
                    usize::MAX.into_expand(scope),
                )
            };
        }
        // The kernel's parameters follow the order the buffers are declared in, which is the launch's.
        macro_rules! project {
            ($ty:ty) => {{
                let weights = buffer!($ty, peer 0);
                let input = buffer!(f32, peer 1);
                let mut output = buffer!(f32, peer 2);
                let (ids, status) = (buffer!(u32, peer 3), buffer!(Atomic<u32>, 4));
                // The launch passes `count` sixth, after the five pointers; only a bounded kernel declares it.
                let count = if s.outputs.is_multiple_of(threads) {
                    0u32.into_expand(scope)
                } else {
                    use cubecl::ir::FuncOpExt;
                    let ty = u32::__expand_as_type(scope);
                    let id = scope.state().entry_func.push_argument(scope.ctx(), ty);
                    scope.kernel_arg(id).into()
                };
                project::expand::<$ty>(
                    scope,
                    &weights,
                    &input,
                    &mut output,
                    &ids,
                    &status,
                    count,
                    [
                        s.inputs,
                        s.outputs,
                        s.experts,
                        s.routes,
                        s.route_stride,
                        s.ids,
                        s.id_stride,
                        s.checked,
                    ],
                    packed,
                    threads,
                )
            }};
        }
        if packed {
            project!(u8)
        } else {
            project!(f32)
        }
        let kernel = CppCompiler::<Cuda>::default()
            .compile(b.build(), &Default::default())
            .map_err(|_| Error::Device("could not lower CUDA indexed projection"))?;
        CString::new(kernel.source)
            .map_err(|_| Error::Invalid("invalid CUDA indexed projection source"))
    }

    // Every bank kind, input layout, check and block size lowers, with only the status word restrict, so CI
    // sees a lowering failure before a device does.
    #[cfg(test)]
    #[test]
    fn every_bank_variant_lowers() -> Result<()> {
        for packed in [false, true] {
            for route_stride in [0, 64] {
                for checked in [0, 1] {
                    for (outputs, threads) in [(128, 128), (64, 64), (32, 32), (40, 128)] {
                        let spec = BankSpec {
                            inputs: 64,
                            outputs,
                            experts: 4,
                            routes: 2,
                            route_stride,
                            ids: 2,
                            id_stride: 2,
                            checked,
                        };
                        let source = source(spec, packed, threads)?;
                        let source = source.to_str().unwrap();
                        let params = source.split("indexed_projection(").nth(1).unwrap();
                        let restricted: Vec<_> = params[..params.find(')').unwrap()]
                            .split(',')
                            .map(|p| p.contains("__restrict__"))
                            .collect();
                        assert_eq!(restricted[..5], [false, false, false, false, true]);
                    }
                }
            }
        }
        Ok(())
    }

    // FP32 and MXFP4 banks, generated against stock `indexed_projection` in the same process, bit for bit:
    // shared and routed inputs, good and out-of-range IDs, and an output count no block size divides.
    #[cfg(test)]
    #[test]
    #[ignore = "requires CUDA and a Pascal-capable NVRTC"]
    fn generated_bank_projection_matches_the_stock_kernel() -> Result<()> {
        use crate::{Device, IndexedLinear, Linear, MxFp4, RowInput, RowProgram};
        let device = Device::Cuda;
        let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
        let dense = |outputs: usize| {
            IndexedLinear::prepare(
                (0..3)
                    .map(|e| {
                        let data = (0..outputs * 64)
                            .map(|i| match hash(i, e) % 23 {
                                0 => -0.,
                                k => (k as f32 - 11.) * 0.37 + i as f32 * 1e-3,
                            })
                            .collect();
                        Linear::dense([outputs, 64], data)
                    })
                    .collect::<Result<_>>()?,
            )
        };
        let mx = |outputs: usize| {
            IndexedLinear::prepare(
                (0..3)
                    .map(|e| {
                        let codes = (0..outputs * 32).map(|i| hash(i, e + 7) as u8).collect();
                        let scales = (0..outputs * 2)
                            .map(|i| 120 + (hash(i, e + 3) % 15) as u8)
                            .collect();
                        MxFp4::from_parts([outputs, 64], codes, scales).map(Linear::from)
                    })
                    .collect::<Result<_>>()?,
            )
        };
        let shared = RowInput::matrix(1..=3, 64)?;
        let routed = RowInput::matrix(1..=3, 128)?;
        let j = RowInput::matrix(1..=3, 2)?;
        let mut x = device.reserve_io(384)?;
        x.fill(384, |i| (hash(i, 99) % 41) as f32 * 0.25 - 5.)?;
        let mut row = device.reserve_io(192)?;
        row.fill(192, |i| (hash(i, 98) % 41) as f32 * 0.25 - 5.)?;
        let mut good = device.reserve_io(6)?;
        good.fill(6, |i| [2u32, 0, 1, 1, 0, 2][i])?;
        let mut bad = device.reserve_io(6)?;
        bad.fill(6, |i| [2u32, 0, 1, 3, 0, 2][i])?;
        for (name, outputs) in [("dense", 96), ("mx", 64), ("dense", 5), ("mx", 40)] {
            let bank = if name == "mx" {
                mx(outputs)?
            } else {
                dense(outputs)?
            };
            for (ids, valid) in [(&good, true), (&bad, false)] {
                for (slot, input, routes) in [(&shared, &row, false), (&routed, &x, true)] {
                    let mut runs = Vec::new();
                    for stock in [true, false] {
                        super::STOCK_BANK.set(stock);
                        let before = LOWERED.get();
                        let mut ws = device.workspace()?;
                        let plan = RowProgram::new(slot).and_then(|p| {
                            p.indexed_project(&bank, &j)?.prepare(&mut ws, usize::MAX)
                        });
                        super::STOCK_BANK.set(false);
                        let plan = plan?;
                        assert_eq!(LOWERED.get() - before, u32::from(!stock));
                        let mut y = device.reserve_io::<f32>(6 * outputs)?;
                        y.poison(if stock { 0xa5 } else { 0x5a })?;
                        let run = plan.run_bound_into(
                            &mut ws,
                            [slot.bind_arg(input), j.bind_arg(ids)],
                            &mut y,
                        );
                        runs.push(run.and_then(|()| {
                            Ok(y.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                        }));
                    }
                    assert_eq!(runs[0], runs[1], "{name} {outputs} routed {routes}");
                    if valid {
                        assert!(
                            runs[0].is_ok(),
                            "{name} {outputs} routed {routes}: {:?}",
                            runs[0]
                        );
                    } else {
                        assert_eq!(
                            runs[0].as_ref().err(),
                            Some(&crate::rows::CHECKED_INDEX_ERROR),
                            "{name} {outputs} routed {routes}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    thread_local!(static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
}
