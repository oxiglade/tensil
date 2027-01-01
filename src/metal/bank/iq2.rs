mod kernel;

use crate::metal::*;
use crate::rows::{BankSpec, StageRun, CHECKED_INDEX_ERROR};
use cubecl_core::Compiler;
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

fn upload<T: Element>(data: &[T]) -> Result<Buffer<T>> {
    let mut buffer = Buffer::new(data.len())?;
    buffer.as_mut_slice().copy_from_slice(data);
    Ok(buffer)
}

// ggml-common.h (llama.cpp 6ea86e84) grids and XS signs, see THIRD_PARTY_NOTICES.
// The reference is rlx-gguf 0.2.19 dequant_typed followed by an ordered FP32 dot.
#[test]
fn packed_iq2_projection() -> Result<()> {
    let mut ws = Workspace::new()?;
    ws.reserve_index_error()?;
    ws.reserve_outputs(1)?;
    let x = upload(
        &(0..6 * 512)
            .map(|i| ((i * 73 % 251) as f32 - 125.) / 113.)
            .collect::<Vec<_>>(),
    )?;
    let mut y = Buffer::<f32>::new(6 * 32)?;
    let mut size = StageRun::default();
    size.size.rows = 2;
    for (xs, name, packed, lut, bits) in [
        (
            true,
            c"project_iq2xs",
            include_bytes!("iq2/xs.packed").as_slice(),
            include_bytes!("iq2/xs.lut").as_slice(),
            include_bytes!("iq2/xs.bits"),
        ),
        (
            false,
            c"project_iq2s",
            include_bytes!("iq2/s.packed").as_slice(),
            include_bytes!("iq2/s.lut").as_slice(),
            include_bytes!("iq2/s.bits"),
        ),
    ] {
        let lowered = CppCompiler::<Metal>::default()
            .compile(kernel::definition(xs), &Default::default())
            .unwrap();
        let pipeline = build_row_pipeline(name, &CString::new(lowered.source).unwrap())?;
        let weights = upload(packed)?;
        let table = upload(lut)?;
        for (route_stride, id_stride) in [(0, 0), (512, 0), (0, 3), (512, 3)] {
            let spec = BankSpec {
                inputs: 512,
                outputs: 32,
                experts: 3,
                routes: 3,
                route_stride,
                ids: 1,
                id_stride,
                checked: 1,
            };
            let plan = BankPlan(
                NonNull::new(unsafe {
                    tensil_metal_bank_prepare(
                        &spec,
                        weights.handle().as_ptr(),
                        table.handle().as_ptr(),
                        pipeline.as_ptr(),
                    )
                })
                .unwrap(),
            );
            unsafe extern "C" {
                fn tensil_metal_bank_pipeline(plan: *const c_void) -> *mut c_void;
            }
            assert_eq!(
                unsafe { tensil_metal_bank_pipeline(plan.0.as_ptr()) },
                pipeline.as_ptr()
            );
            let batch = Batch::new(
                vec![(Stage::Indexed(plan), 0, 2)],
                std::iter::empty(),
                vec![],
                None,
                vec![],
                vec![],
                Default::default(),
                vec![],
                vec![],
                vec![],
                SwiGlu::default(),
                false,
                false,
                0,
            )?;
            for ids in [[2, 3, 2, 1, u32::MAX, 0], [2, 0, 2, 1, 2, 0]] {
                let indices = upload(&ids)?;
                y.as_mut_slice().fill(f32::NAN);
                // Slots 0 and 1 are read-only. Slot 2 holds both tokens' three 32-wide rows.
                let result = unsafe {
                    batch.run(
                        &mut ws,
                        None,
                        false,
                        &[y.binding()],
                        [false],
                        &[],
                        &[size],
                        &[x.binding(), indices.binding()],
                    )
                };
                assert_eq!(
                    result,
                    if ids[1] == 3 {
                        Err(CHECKED_INDEX_ERROR)
                    } else {
                        Ok(())
                    }
                );
                for (i, v) in y.as_slice().iter().enumerate() {
                    let route = i / 32;
                    let id = ids[route / 3 * id_stride as usize + route % 3] as usize;
                    let row = if route_stride == 0 { route / 3 } else { route };
                    let expected = if id >= 3 {
                        0
                    } else {
                        let at = ((row * 3 + id) * 32 + i % 32) * 4;
                        u32::from_le_bytes(bits[at..at + 4].try_into().unwrap())
                    };
                    assert_eq!(
                        v.to_bits(),
                        expected,
                        "{name:?} strides {route_stride}/{id_stride} at {i}"
                    );
                }
            }
        }
    }
    Ok(())
}

fn compile(name: &'static str) -> Result<NonNull<c_void>> {
    let lowered = CppCompiler::<Metal>::default()
        .compile(kernel::named(name), &Default::default())
        .unwrap();
    build_row_pipeline(
        &CString::new(name).unwrap(),
        &CString::new(lowered.source).unwrap(),
    )
}

fn batch(
    pipeline: NonNull<c_void>,
    spec: BankSpec,
    weights: &Buffer<u8>,
    table: &Buffer<u8>,
) -> Result<Batch> {
    let plan = BankPlan(
        NonNull::new(unsafe {
            tensil_metal_bank_prepare(
                &spec,
                weights.handle().as_ptr(),
                table.handle().as_ptr(),
                pipeline.as_ptr(),
            )
        })
        .unwrap(),
    );
    unsafe extern "C" {
        fn tensil_metal_bank_pipeline(plan: *const c_void) -> *mut c_void;
    }
    assert_eq!(
        unsafe { tensil_metal_bank_pipeline(plan.0.as_ptr()) },
        pipeline.as_ptr()
    );
    Batch::new(
        vec![(Stage::Indexed(plan), 0, 2)],
        std::iter::empty(),
        vec![],
        None,
        vec![],
        vec![],
        Default::default(),
        vec![],
        vec![],
        vec![],
        SwiGlu::default(),
        false,
        false,
        0,
    )
}

fn input(i: usize) -> f32 {
    ((i * 73 % 251) as f32 - 125.) / 113.
}

fn reference(bits: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(bits[i * 4..i * 4 + 4].try_into().unwrap())
}

#[test]
fn packed_iq3_down() -> Result<()> {
    let mut ws = Workspace::new()?;
    ws.reserve_index_error()?;
    ws.reserve_outputs(1)?;
    let weights = upload(include_bytes!("iq2/xxs.packed"))?;
    let table = upload(include_bytes!("iq2/xxs.lut"))?;
    let bits = include_bytes!("iq2/xxs.bits");
    let pipeline = compile("project_iq3xxs")?;
    let x = upload(
        &(0..8 * 512)
            .map(|i| input(i % (6 * 512)))
            .collect::<Vec<_>>(),
    )?;
    for (routes, route_stride, id_stride) in
        [(8, 512, 0), (3, 0, 0), (3, 512, 0), (3, 0, 3), (3, 512, 3)]
    {
        let mut size = StageRun::default();
        size.size.rows = if routes == 8 { 1 } else { 2 };
        let spec = BankSpec {
            inputs: 512,
            outputs: 32,
            experts: 3,
            routes,
            route_stride,
            ids: 1,
            id_stride,
            checked: 1,
        };
        let plan = batch(pipeline, spec, &weights, &table)?;
        let mut y = Buffer::<f32>::new((routes * size.size.rows) as usize * 32)?;
        for bad in [true, false] {
            let mut ids = [2u32, 0, 2, 1, 2, 0, 2, 1];
            if bad {
                if routes == 8 {
                    ids[7] = 3;
                } else {
                    ids[1] = 3;
                    ids[4] = u32::MAX;
                }
            }
            let indices = upload(&ids)?;
            y.as_mut_slice().fill(f32::NAN);
            // Each live route owns 32 outputs and reads at most one 512-wide input.
            let result = unsafe {
                plan.run(
                    &mut ws,
                    None,
                    false,
                    &[y.binding()],
                    [false],
                    &[],
                    &[size],
                    &[x.binding(), indices.binding()],
                )
            };
            assert_eq!(
                result,
                if bad {
                    Err(CHECKED_INDEX_ERROR)
                } else {
                    Ok(())
                }
            );
            for (i, v) in y.as_slice().iter().enumerate() {
                let route = i / 32;
                let token = route / routes as usize;
                let id = ids[token * id_stride as usize + route % routes as usize] as usize;
                let row = if route_stride == 0 { token } else { route % 6 };
                let expected = if id >= 3 {
                    0
                } else {
                    reference(bits, (row * 3 + id) * 32 + i % 32)
                };
                assert_eq!(
                    v.to_bits(),
                    expected,
                    "IQ3 down routes={routes} strides={route_stride}/{id_stride} bad={bad} at {i}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn grouped_experts() -> Result<()> {
    let mut ws = Workspace::new()?;
    ws.reserve_index_error()?;
    ws.reserve_outputs(1)?;
    let mut size = StageRun::default();
    size.size.rows = 1;
    let x = upload(
        &(0..16 * 512)
            .map(|i| input(i % (6 * 512)))
            .collect::<Vec<_>>(),
    )?;
    let mut y = Buffer::<f32>::new(16 * 32)?;
    let ids = [2, 0, 1, 1, 0, 2, 2, 0, 1, 0, 2, 0, 2, 1, 0, 0];
    // Seven, four and five routes. Equal route numbers mark the unpaired tails.
    let groups = [
        [0u32, 1, 4],
        [0, 7, 9],
        [0, 11, 14],
        [0, 15, 15],
        [1, 2, 3],
        [1, 8, 13],
        [2, 0, 5],
        [2, 6, 10],
        [2, 12, 12],
    ];
    for (name, packed, lut, bits) in [
        (
            "grouped_iq2xs",
            include_bytes!("iq2/xs.packed").as_slice(),
            include_bytes!("iq2/xs.lut").as_slice(),
            include_bytes!("iq2/xs.bits"),
        ),
        (
            "grouped_iq2s",
            include_bytes!("iq2/s.packed").as_slice(),
            include_bytes!("iq2/s.lut").as_slice(),
            include_bytes!("iq2/s.bits"),
        ),
        (
            "grouped_iq3xxs",
            include_bytes!("iq2/xxs.packed").as_slice(),
            include_bytes!("iq2/xxs.lut").as_slice(),
            include_bytes!("iq2/xxs.bits"),
        ),
    ] {
        let pipeline = compile(name)?;
        let weights = upload(packed)?;
        let table = upload(lut)?;
        for route_stride in [0, 1] {
            let spec = BankSpec {
                inputs: 512,
                outputs: 32,
                experts: 3,
                routes: groups.len() as u32,
                route_stride,
                ids: 1,
                id_stride: 0,
                checked: 1,
            };
            let batch = batch(pipeline, spec, &weights, &table)?;
            let mut routes = upload(groups.as_flattened())?;
            for invalid in [Some((1, 3)), None, Some((8, u32::MAX)), None] {
                routes.as_mut_slice().copy_from_slice(groups.as_flattened());
                if let Some((group, id)) = invalid {
                    routes.as_mut_slice()[group * 3] = id;
                }
                y.as_mut_slice().fill(f32::NAN);
                // Every route owns one disjoint 32-wide slice, including invalid IDs.
                let result = unsafe {
                    batch.run(
                        &mut ws,
                        None,
                        false,
                        &[y.binding()],
                        [false],
                        &[],
                        &[size],
                        &[x.binding(), routes.binding()],
                    )
                };
                assert_eq!(
                    result,
                    if invalid.is_some() {
                        Err(CHECKED_INDEX_ERROR)
                    } else {
                        Ok(())
                    }
                );
                for (i, v) in y.as_slice().iter().enumerate() {
                    let route = i / 32;
                    let row = if route_stride == 0 {
                        route / 8
                    } else {
                        route % 6
                    };
                    let expected =
                        if matches!((invalid, route), (Some((1, _)), 7 | 9) | (Some((8, _)), 12)) {
                            0
                        } else {
                            reference(bits, (row * 3 + ids[route]) * 32 + i % 32)
                        };
                    assert_eq!(
                        v.to_bits(),
                        expected,
                        "{name} stride {route_stride} invalid={invalid:?} at {i}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn dense_projections() -> Result<()> {
    let mut ws = Workspace::new()?;
    ws.reserve_index_error()?;
    ws.reserve_outputs(1)?;
    let mut size = StageRun::default();
    size.size.rows = 1;
    let spec = BankSpec {
        inputs: 2048,
        outputs: 32,
        experts: 1,
        routes: 1,
        route_stride: 0,
        ids: 1,
        id_stride: 0,
        checked: 1,
    };
    let unused = upload(&[0u8])?;
    for (name, packed, bits, rows) in [
        (
            "project_q5",
            include_bytes!("iq2/q5.packed").as_slice(),
            include_bytes!("iq2/q5.bits").as_slice(),
            &[1usize][..],
        ),
        (
            "project_q6",
            include_bytes!("iq2/q6.packed").as_slice(),
            include_bytes!("iq2/q6.bits").as_slice(),
            &[1][..],
        ),
        (
            "project_q5_batch",
            include_bytes!("iq2/q5.packed").as_slice(),
            include_bytes!("iq2/q5.bits").as_slice(),
            &[3, 16][..],
        ),
    ] {
        let weights = upload(packed)?;
        let plan = batch(compile(name)?, spec, &unused, &unused)?;
        for &active in rows {
            let (lanes, stride) = if active == 1 { (1, 32) } else { (16, 12288) };
            let mut x = Buffer::<f32>::new(2048 * lanes)?;
            for i in 0..2048 {
                for r in 0..active {
                    x.as_mut_slice()[i * lanes + r] = input(r * 2048 + i);
                }
            }
            let mut y = Buffer::<f32>::new(lanes * stride)?;
            y.as_mut_slice().fill(f32::NAN);
            // Dense uses buffer 2 for weights. Only the first 32 columns of each lane are dispatched.
            unsafe {
                plan.run(
                    &mut ws,
                    None,
                    false,
                    &[y.binding()],
                    [false],
                    &[],
                    &[size],
                    &[x.binding(), weights.binding()],
                )?;
            }
            for (r, row) in y.as_slice().chunks_exact(stride).enumerate() {
                for (c, v) in row[..32].iter().enumerate() {
                    let expected = if r < active {
                        reference(bits, r * 32 + c)
                    } else {
                        0
                    };
                    assert_eq!(v.to_bits(), expected, "{name} active={active} at {r}/{c}");
                }
                assert!(row[32..].iter().all(|v| v.is_nan()));
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "CPU and Metal exp may round differently; run with --ignored --nocapture"]
fn expert_swiglu_diagnostic() -> Result<()> {
    let mut ws = Workspace::new()?;
    ws.reserve_index_error()?;
    ws.reserve_outputs(1)?;
    let mut size = StageRun::default();
    size.size.rows = 1;
    let spec = BankSpec {
        inputs: 32,
        outputs: 32,
        experts: 1,
        routes: 1,
        route_stride: 0,
        ids: 1,
        id_stride: 0,
        checked: 1,
    };
    let unused = upload(&[0u8])?;
    let up = upload(&(0..32).map(input).collect::<Vec<_>>())?;
    let gate = upload(&(0..32).map(|i| input(i + 32) * 4.).collect::<Vec<_>>())?;
    let expected: Vec<_> = gate
        .as_slice()
        .iter()
        .zip(up.as_slice())
        .map(|(&g, &u)| g * (1. / (1. + (-g).exp())) * u)
        .collect();
    let plan = batch(compile("swiglu")?, spec, &unused, &unused)?;
    // The activation reads and replaces the 32 gate values. The up input stays separate.
    unsafe {
        plan.run(
            &mut ws,
            None,
            false,
            &[gate.binding()],
            [true],
            &[],
            &[size],
            &[up.binding(), unused.binding()],
        )?;
    }
    let mut largest = None;
    for (i, (&gpu, cpu)) in gate.as_slice().iter().zip(expected).enumerate() {
        let diff = (gpu - cpu).abs();
        if !diff.is_finite() {
            println!("SwiGLU: nonfinite difference at {i}, CPU={cpu}, Metal={gpu}");
        } else if largest.is_none_or(|(max, _)| diff > max) {
            largest = Some((diff, i));
        }
    }
    match largest {
        Some((diff, i)) => println!("SwiGLU: largest finite absolute difference={diff:e} at {i}"),
        None => println!("SwiGLU: no finite differences"),
    }
    Ok(())
}
