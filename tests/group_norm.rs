use tensil::{Device, Dim, Error, Input, Outputs, Tensor};

#[test]
fn group_norm_preserves_diffusion_bits_and_live_batch() -> Result<(), Error> {
    let batch = Dim::dynamic(1..=2)?;
    let slot = Input::new((batch, 64, 2, 3))?;
    let x = Tensor::input(&slot);
    let norm = x.group_norm(32, 1e-5)?;
    assert_eq!(norm.dims(), x.dims());
    let reference = x
        .reshape((batch, 32, 12))?
        .layer_norm(2, 1e-5)?
        .reshape(x.dims())?;
    let mut outputs = Outputs::new();
    let actual = outputs.request(&norm);
    let expected = outputs.request(&reference);
    let device = Device::Scalar;
    let mut exec = outputs.prepare_in(device.workspace()?)?;
    let mut input = slot.reserve(device)?;
    let mut a = actual.reserve(device)?;
    let mut b = expected.reserve(device)?;
    for n in [2, 1] {
        let shape = [n, 64, 2, 3];
        input.fill(shape, |i| ((i * 17 + n) % 79) as f32 / 16. - 2.)?;
        exec.run(&input, [actual.bind(&mut a), expected.bind(&mut b)])?;
        assert_eq!(a.shape(), Some(shape));
        assert_eq!(b.shape(), Some(shape));
        for (got, want) in a.read()?.iter().zip(b.read()?) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }
    Ok(())
}

#[test]
fn group_norm_without_spatial_axes() -> Result<(), Error> {
    let x = Tensor::constant([1, 4], &[1., 3., 9., 7.])?;
    let mut outputs = Outputs::new();
    let norm = outputs.request(&x.group_norm(2, 3.)?);
    let mut y = norm.reserve(Device::Scalar)?;
    let mut exec = outputs.prepare_in(Device::Scalar.workspace()?)?;
    exec.run([], [norm.bind(&mut y)])?;
    assert_eq!(y.read()?, &[-0.5, 0.5, 0.5, -0.5]);
    Ok(())
}

#[test]
fn group_norm_requires_whole_channels_and_fixed_non_batch_axes() -> Result<(), Error> {
    let x = Tensor::input(&Input::new([1, 48, 2, 2])?);
    assert!(matches!(x.group_norm(32, 1e-5), Err(Error::Invalid(_))));
    assert!(matches!(x.group_norm(0, 1e-5), Err(Error::Invalid(_))));
    let vector = Tensor::input(&Input::new([4])?);
    assert!(matches!(vector.group_norm(1, 1e-5), Err(Error::Invalid(_))));
    let d = Dim::dynamic(2..=4)?;
    for shape in [[1.into(), d, 4.into()], [1.into(), 4.into(), d]] {
        let x = Tensor::input(&Input::new(shape)?);
        assert!(matches!(x.group_norm(2, 1e-5), Err(Error::Unsupported(_))));
    }
    Ok(())
}
