use std::collections::HashMap;
use tensil::{Conv2d, Error, Linear, Tensor};

type Result<T> = std::result::Result<T, Error>;
pub(crate) type Weights = HashMap<String, (Vec<usize>, Vec<f32>)>;

#[cfg(test)]
mod blocks;
#[cfg(test)]
mod chain;
#[cfg(test)]
mod clip;
#[cfg(test)]
mod device;
#[cfg(test)]
mod vae;

struct Model(Weights);

impl Model {
    fn take<const R: usize>(&mut self, name: &str, shape: [usize; R]) -> Vec<f32> {
        let (actual, data) = self
            .0
            .remove(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(actual, shape, "{name}");
        data
    }

    fn weight<const R: usize>(&mut self, name: &str, shape: [usize; R]) -> Result<Tensor<R>> {
        Tensor::constant_owned(shape, self.take(name, shape))
    }

    fn linear(&mut self, x: &Tensor<3>, name: &str, width: usize, bias: bool) -> Result<Tensor<3>> {
        let shape = [width, x.dims()[2].max()];
        let layer = Linear::dense(shape, self.take(&format!("{name}.weight"), shape))?;
        let y = x.project(&layer)?;
        if bias {
            y.add(&self.weight(&format!("{name}.bias"), [width])?)
        } else {
            Ok(y)
        }
    }

    fn conv(
        &mut self,
        x: &Tensor<4>,
        name: &str,
        c: usize,
        kernel: usize,
        stride: usize,
    ) -> Result<Tensor<4>> {
        let filter = self.weight(
            &format!("{name}.weight"),
            [c, x.dims()[1].max(), kernel, kernel],
        )?;
        let bias = self
            .weight(&format!("{name}.bias"), [c])?
            .reshape([c, 1, 1])?;
        x.conv2d(
            &filter,
            Conv2d {
                stride: [stride; 2],
                padding: [[kernel / 2; 2]; 2],
                ..Conv2d::default()
            },
        )?
        .add(&bias)
    }

    fn group_norm(&mut self, x: &Tensor<4>, name: &str, eps: f32) -> Result<Tensor<4>> {
        let [n, c, h, w] = x.dims().map(|d| d.max());
        let gain = self
            .weight(&format!("{name}.weight"), [c])?
            .reshape([c, 1, 1])?;
        let bias = self
            .weight(&format!("{name}.bias"), [c])?
            .reshape([c, 1, 1])?;
        x.reshape([n, 32, c * h * w / 32])?
            .layer_norm(2, eps)?
            .reshape([n, c, h, w])?
            .mul(&gain)?
            .add(&bias)
    }

    fn layer_norm(&mut self, x: &Tensor<3>, name: &str) -> Result<Tensor<3>> {
        let shape = [x.dims()[2].max()];
        x.layer_norm(2, 1e-5)?
            .mul(&self.weight(&format!("{name}.weight"), shape)?)?
            .add(&self.weight(&format!("{name}.bias"), shape)?)
    }

    fn resnet(
        &mut self,
        x: &Tensor<4>,
        time: &Tensor<3>,
        name: &str,
        c: usize,
    ) -> Result<Tensor<4>> {
        let y = self.group_norm(x, &format!("{name}.norm1"), 1e-5)?.silu();
        let y = self.conv(&y, &format!("{name}.conv1"), c, 3, 1)?;
        let t = self
            .linear(time, &format!("{name}.time_emb_proj"), c, true)?
            .reshape([1, c, 1, 1])?;
        let y = self
            .group_norm(&y.add(&t)?, &format!("{name}.norm2"), 1e-5)?
            .silu();
        let y = self.conv(&y, &format!("{name}.conv2"), c, 3, 1)?;
        if x.dims()[1].max() == c {
            y.add(x)
        } else {
            y.add(&self.conv(x, &format!("{name}.conv_shortcut"), c, 1, 1)?)
        }
    }

    fn attention(&mut self, x: &Tensor<3>, ctx: &Tensor<3>, name: &str) -> Result<Tensor<3>> {
        let [n, queries, c] = x.dims().map(|d| d.max());
        let keys = ctx.dims()[1].max();
        let dim = c / 8;
        let q = self
            .linear(x, &format!("{name}.to_q"), c, false)?
            .reshape([n, queries, 8, dim])?
            .permute([0, 2, 1, 3])?;
        let k = self
            .linear(ctx, &format!("{name}.to_k"), c, false)?
            .reshape([n, keys, 8, dim])?
            .permute([0, 2, 3, 1])?;
        let v = self
            .linear(ctx, &format!("{name}.to_v"), c, false)?
            .reshape([n, keys, 8, dim])?
            .permute([0, 2, 1, 3])?;
        let scores = &q.matmul(&k)? * (dim as f32).sqrt().recip();
        let y = scores
            .softmax(3)?
            .matmul(&v)?
            .permute([0, 2, 1, 3])?
            .reshape([n, queries, c])?;
        self.linear(&y, &format!("{name}.to_out.0"), c, true)
    }

    fn transformer(&mut self, x: &Tensor<4>, text: &Tensor<3>, name: &str) -> Result<Tensor<4>> {
        let [n, c, h, w] = x.dims().map(|d| d.max());
        let y = self.group_norm(x, &format!("{name}.norm"), 1e-6)?;
        let y = self
            .conv(&y, &format!("{name}.proj_in"), c, 1, 1)?
            .permute([0, 2, 3, 1])?
            .reshape([n, h * w, c])?;
        let block = format!("{name}.transformer_blocks.0");
        let norm = self.layer_norm(&y, &format!("{block}.norm1"))?;
        let y = y.add(&self.attention(&norm, &norm, &format!("{block}.attn1"))?)?;
        let norm = self.layer_norm(&y, &format!("{block}.norm2"))?;
        let y = y.add(&self.attention(&norm, text, &format!("{block}.attn2"))?)?;
        let norm = self.layer_norm(&y, &format!("{block}.norm3"))?;
        let projected = self.linear(&norm, &format!("{block}.ff.net.0.proj"), c * 8, true)?;
        let ff = projected
            .narrow(2, 0, c * 4)?
            .mul(&projected.narrow(2, c * 4, c * 4)?.gelu())?;
        let y = y
            .add(&self.linear(&ff, &format!("{block}.ff.net.2"), c, true)?)?
            .reshape([n, h, w, c])?
            .permute([0, 3, 1, 2])?;
        self.conv(&y, &format!("{name}.proj_out"), c, 1, 1)?.add(x)
    }
}

// SD 1.x layout: convolutional projections, one transformer per attention and a guidance pair.
pub(crate) fn predictions(
    weights: Weights,
    stages: &[(usize, bool)],
    latent: &Tensor<4>,
    text: &Tensor<3>,
    timestep: &Tensor<1>,
) -> Result<[Tensor<4>; 3]> {
    let mut net = Model(weights);
    let first = stages[0].0;
    let half = first / 2;
    let indices = (0..half).map(|i| i as f32).collect::<Vec<_>>();
    let indices = Tensor::constant([1, 1, half], &indices)?;
    let angles = (&indices * (-10000_f32.ln() / half as f32))
        .exp()
        .mul(timestep)?;
    let time = Tensor::concat(&[&angles.cos(), &angles.sin()], 2)?;
    let time = net
        .linear(&time, "time_embedding.linear_1", 4 * first, true)?
        .silu();
    let time = net
        .linear(&time, "time_embedding.linear_2", 4 * first, true)?
        .silu();
    let mut x = net.conv(
        &Tensor::concat(&[latent, latent], 0)?,
        "conv_in",
        first,
        3,
        1,
    )?;
    let mut skips = vec![x.clone()];
    for (i, &(c, attention)) in stages.iter().enumerate() {
        for j in 0..2 {
            x = net.resnet(&x, &time, &format!("down_blocks.{i}.resnets.{j}"), c)?;
            if attention {
                x = net.transformer(&x, text, &format!("down_blocks.{i}.attentions.{j}"))?;
            }
            skips.push(x.clone());
        }
        if i + 1 < stages.len() {
            x = net.conv(&x, &format!("down_blocks.{i}.downsamplers.0.conv"), c, 3, 2)?;
            skips.push(x.clone());
        }
    }
    let mid = stages.last().unwrap().0;
    x = net.resnet(&x, &time, "mid_block.resnets.0", mid)?;
    x = net.transformer(&x, text, "mid_block.attentions.0")?;
    x = net.resnet(&x, &time, "mid_block.resnets.1", mid)?;
    for (i, &(c, attention)) in stages.iter().rev().enumerate() {
        for j in 0..3 {
            x = Tensor::concat(&[&x, &skips.pop().unwrap()], 1)?;
            x = net.resnet(&x, &time, &format!("up_blocks.{i}.resnets.{j}"), c)?;
            if attention {
                x = net.transformer(&x, text, &format!("up_blocks.{i}.attentions.{j}"))?;
            }
        }
        if i + 1 < stages.len() {
            let [_, _, h, w] = x.dims().map(|d| d.max());
            x = x
                .reshape([2, c, h, 1, w, 1])?
                .broadcast_to([2, c, h, 2, w, 2])?
                .reshape([2, c, 2 * h, 2 * w])?;
            x = net.conv(&x, &format!("up_blocks.{i}.upsamplers.0.conv"), c, 3, 1)?;
        }
    }
    assert!(skips.is_empty());
    let x = net.group_norm(&x, "conv_norm_out", 1e-5)?.silu();
    let x = net.conv(&x, "conv_out", 4, 3, 1)?;
    assert!(
        net.0.is_empty(),
        "unused checkpoint weights: {:?}",
        net.0.keys()
    );
    let (u, c) = (x.narrow(0, 0, 1)?, x.narrow(0, 1, 1)?);
    let guided = u.add(&(&c.sub(&u)? * 3.5))?;
    Ok([u, c, guided])
}
