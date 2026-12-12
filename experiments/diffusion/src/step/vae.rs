use super::{Model, Result, Tensor};
use std::path::Path;
use tensil::{Device, Input, Outputs};

fn block(model: &mut Model, x: &Tensor<4>, name: &str, c: usize) -> Result<Tensor<4>> {
    let mut y = x.clone();
    for i in [1, 2] {
        y = model
            .group_norm(&y, &format!("{name}.norm{i}"), 1e-6)?
            .silu();
        y = model.conv(&y, &format!("{name}.conv{i}"), c, 3, 1)?;
    }
    if x.dims()[1].max() == c {
        x.add(&y)
    } else {
        model
            .conv(x, &format!("{name}.conv_shortcut"), c, 1, 1)?
            .add(&y)
    }
}

pub(super) fn decode(model: &mut Model, latent: &Input<4>) -> Result<Tensor<4>> {
    let [_, _, h, w] = latent.dims().map(|d| d.max());
    let x = Tensor::input(latent).div(&Tensor::constant([1], &[0.18215])?)?;
    let x = model.conv(&x, "post_quant_conv", 4, 1, 1)?;
    let x = model.conv(&x, "decoder.conv_in", 64, 3, 1)?;
    let x = block(model, &x, "decoder.mid_block.resnets.0", 64)?;
    let name = "decoder.mid_block.attentions.0";
    let y = model
        .group_norm(&x, &format!("{name}.group_norm"), 1e-6)?
        .reshape([1, 64, h * w])?
        .permute([0, 2, 1])?;
    let mut project =
        |input: &Tensor<3>, suffix| model.linear(input, &format!("{name}.{suffix}"), 64, true);
    let scores = &project(&y, "to_q")?.matmul(&project(&y, "to_k")?.permute([0, 2, 1])?)? * 0.125;
    let context = scores.softmax(2)?.matmul(&project(&y, "to_v")?)?;
    let x = x.add(
        &project(&context, "to_out.0")?
            .permute([0, 2, 1])?
            .reshape([1, 64, h, w])?,
    )?;
    let mut x = block(model, &x, "decoder.mid_block.resnets.1", 64)?;
    for (i, c) in [64, 32].into_iter().enumerate() {
        for j in 0..2 {
            x = block(model, &x, &format!("decoder.up_blocks.{i}.resnets.{j}"), c)?;
        }
        if i == 0 {
            x = x
                .reshape([1, c, h, 1, w, 1])?
                .broadcast_to([1, c, h, 2, w, 2])?
                .reshape([1, c, 2 * h, 2 * w])?;
            x = model.conv(&x, "decoder.up_blocks.0.upsamplers.0.conv", c, 3, 1)?;
        }
    }
    let x = model.group_norm(&x, "decoder.conv_norm_out", 1e-6)?.silu();
    model.conv(&x, "decoder.conv_out", 3, 3, 1)
}

#[test]
#[ignore = "requires generate_vae.py fixtures"]
fn vae_decoded_latents() -> crate::Result<()> {
    check_vae(Device::Scalar)
}

pub(super) fn check_vae(device: Device) -> crate::Result<()> {
    let mut model = Model(crate::weights(Path::new("target/vae.safetensors"))?);
    let shape = [1, 4, 6, 10];
    let latent = Input::new(shape)?;
    let mut outputs = Outputs::new();
    let out = outputs.request(&decode(&mut model, &latent)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut buf = latent.reserve(device)?;
    let mut dst = out.reserve(device)?;
    let mut run = |input: &[f32]| -> crate::Result<Vec<f32>> {
        buf.fill(shape, |i| input[i])?;
        let before = crate::ALLOCS.get();
        plan.run(&mut ws, [latent.bind(&buf)], [out.bind(&mut dst)])?;
        let actual = dst.read()?;
        assert_eq!(crate::ALLOCS.get(), before);
        Ok(actual.to_vec())
    };
    let pixel = |x: f32| ((x * 0.5 + 0.5).clamp(0., 1.) * 255.).round_ties_even() as u8;
    for source in ["tensil", "diffusers"] {
        let mut decode = |prefix| -> crate::Result<_> {
            let name = format!("{source}.{prefix}");
            let input = model.take(&format!("{name}latent"), shape);
            let actual = run(&input)?;
            let expected = model.take(&format!("{name}decoded"), [1, 3, 12, 20]);
            let unscaled = model.take(&format!("{name}unscaled"), [1, 3, 12, 20]);
            assert_eq!(actual.len(), expected.len());
            let mut error = 0f32;
            let mut wrong = 0f32;
            let mut matched = 0;
            for ((&a, b), c) in actual.iter().zip(expected).zip(unscaled) {
                assert!(a.is_finite() && b.is_finite() && c.is_finite());
                error = error.max((a - b).abs());
                wrong = wrong.max((a - c).abs());
                matched += usize::from(pixel(a) == pixel(b));
            }
            println!("{name}decoded: max_abs={error:e} unscaled={wrong:e} u8={matched}/720");
            assert!(error <= 5e-6 && wrong > 5e-6);
            super::device::snapshot(device, &format!("7.vae.{name}decoded"), &actual)?;
            Ok((input, actual))
        };
        let (input, a) = decode("")?;
        let (_, b) = decode("decoy.")?;
        assert_ne!(a, b);
        assert!(a
            .iter()
            .map(|x| x.to_bits())
            .eq(run(&input)?.iter().map(|x| x.to_bits())));
    }
    assert!(model.0.is_empty());
    Ok(())
}
