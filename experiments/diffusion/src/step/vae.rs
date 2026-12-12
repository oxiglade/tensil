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

#[test]
#[ignore = "requires generate_vae.py fixtures"]
fn vae_decoded_latents() -> crate::Result<()> {
    let mut model = Model(crate::weights(Path::new("target/vae.safetensors"))?);
    let shape = [1, 4, 6, 10];
    let latent = Input::new(shape)?;
    let x = Tensor::input(&latent).div(&Tensor::constant([1], &[0.18215])?)?;
    let x = model.conv(&x, "post_quant_conv", 4, 1, 1)?;
    let x = model.conv(&x, "decoder.conv_in", 64, 3, 1)?;
    let x = block(&mut model, &x, "decoder.mid_block.resnets.0", 64)?;
    let name = "decoder.mid_block.attentions.0";
    let y = model
        .group_norm(&x, &format!("{name}.group_norm"), 1e-6)?
        .reshape([1, 64, 60])?
        .permute([0, 2, 1])?;
    let mut project =
        |input: &Tensor<3>, suffix| model.linear(input, &format!("{name}.{suffix}"), 64, true);
    let scores = &project(&y, "to_q")?.matmul(&project(&y, "to_k")?.permute([0, 2, 1])?)? * 0.125;
    let context = scores.softmax(2)?.matmul(&project(&y, "to_v")?)?;
    let x = x.add(
        &project(&context, "to_out.0")?
            .permute([0, 2, 1])?
            .reshape([1, 64, 6, 10])?,
    )?;
    let mut x = block(&mut model, &x, "decoder.mid_block.resnets.1", 64)?;
    for (i, c) in [64, 32].into_iter().enumerate() {
        for j in 0..2 {
            x = block(
                &mut model,
                &x,
                &format!("decoder.up_blocks.{i}.resnets.{j}"),
                c,
            )?;
        }
        if i == 0 {
            x = x
                .reshape([1, c, 6, 1, 10, 1])?
                .broadcast_to([1, c, 6, 2, 10, 2])?
                .reshape([1, c, 12, 20])?;
            x = model.conv(&x, "decoder.up_blocks.0.upsamplers.0.conv", c, 3, 1)?;
        }
    }
    let x = model.group_norm(&x, "decoder.conv_norm_out", 1e-6)?.silu();
    let x = model.conv(&x, "decoder.conv_out", 3, 3, 1)?;
    let mut outputs = Outputs::new();
    let out = outputs.request(&x);
    let device = Device::Scalar;
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut buf = latent.reserve(device)?;
    let mut dst = out.reserve(device)?;
    for prefix in ["", "decoy."] {
        let input = model.take(&format!("{prefix}latent"), shape);
        buf.fill(shape, |i| input[i])?;
        plan.run(&mut ws, [latent.bind(&buf)], [out.bind(&mut dst)])?;
        let actual = dst.read()?;
        let expected = model.take(&format!("{prefix}decoded"), [1, 3, 12, 20]);
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() <= 2e-5, "{prefix}decoded[{i}]: {a} vs {b}");
        }
    }
    assert!(model.0.is_empty());
    Ok(())
}
