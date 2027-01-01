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
