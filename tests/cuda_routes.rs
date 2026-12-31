#![cfg(tensil_cuda)]

use tensil::{Binary, Device, Error, RowInput, RowProgram};

// Keep this test in its own process: the compiler latch is shared by all workspaces.
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_fixed_add_route() -> Result<(), Error> {
    let mut ws = Device::Cuda.workspace()?;
    assert_eq!(ws.cuda_status().unwrap().compiler, None);
    let x = RowInput::matrix(1..=2, 17)?;
    let y = RowInput::matrix(1..=2, 17)?;
    RowProgram::new(&x)?
        .binary(Binary::Add, &y)?
        .prepare(&mut ws, 0)?;
    assert_eq!(
        ws.cuda_status().unwrap().compiler.is_some(),
        cfg!(feature = "cubecl")
    );
    Ok(())
}
