use tensil::{Device, Dim, Error, Input, Linear, Outputs, Tensor};

fn example(device: Device) -> Result<(), Error> {
    let proj = Linear::from_rows(vec![[2., -1., 0.], [0., 1., 3.]])?;
    let rows = Dim::dynamic(1..=512)?;
    let (x, r) = (Input::new((rows, 3))?, Input::new((rows, 2))?);
    let y = Tensor::input(&x)
        .project(&proj)?
        .add(&Tensor::input(&r))?
        .relu();
    let mut outputs = Outputs::new();
    let out = outputs.request(&y);
    let mut exec = outputs.prepare_in(device.workspace()?, usize::MAX)?;

    let (mut input, mut residual) = (x.reserve(device)?, r.reserve(device)?);
    let mut result = out.reserve(device)?;
    for n in [7, 8, 7] {
        input.fill([n, 3], |k| [(k / 3) as f32, 1., -1.][k % 3])?;
        residual.fill([n, 2], |k| [1., 3.][k % 2])?;
        exec.run((&residual, &input), [out.bind(&mut result)])?;
        let values = result.read()?;
        println!(
            "{device:?}: {} rows, last = {:?}",
            values.len() / 2,
            &values[values.len() - 2..]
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
