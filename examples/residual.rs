use tensil::{Device, Error, Linear, RowInput};

fn example(device: Device) -> Result<(), Error> {
    let proj = Linear::from_rows(vec![[2., -1., 0.], [0., 1., 3.]])?;
    let x = proj.input(1..=512);
    let projected = proj.forward(&x);
    let r = RowInput::like(&projected);
    let y = projected.add(&r).relu();
    let mut block = device.prepare(&y)?;

    let mut input = device.buffer_for(&x)?;
    let mut residual = device.buffer_for(&r)?;
    let mut out = block.output_buffer()?;
    for n in [7, 8, 7] {
        let input = input.fill_rows(..n, |i, row| row.copy_from_slice(&[i as f32, 1., -1.]))?;
        let residual = residual.fill_rows(..n, |_, row| row.copy_from_slice(&[1., 3.]))?;
        let active = block.run_into((x.bind(&input), r.bind(&residual)), &mut out)?;
        println!(
            "{device:?}: {} rows, last = {:?}",
            active.len(),
            active.iter().last().unwrap()
        );
    }
    Ok(())
}

fn main() -> Result<(), Error> {
    example(Device::Scalar)?;
    #[cfg(tensil_metal)]
    example(Device::Metal)?;
    #[cfg(tensil_cuda)]
    example(Device::Cuda)?;
    Ok(())
}
