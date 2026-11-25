use std::collections::HashMap;
use tensil::{
    conv2d_into, group_norm_into, layer_norm_into, scaled_dot_product_attention_into, Conv2d,
    Error, TensorView, Unary,
};

type Result<T> = std::result::Result<T, Error>;
type Kernel = Box<dyn FnMut(&[Vec<f32>], &mut [f32]) -> Result<()>>;
pub(crate) type Weights = HashMap<String, (Vec<usize>, Vec<f32>)>;

#[derive(Clone, Copy)]
struct Slot<const R: usize>(usize, [usize; R]);

impl<const R: usize> Slot<R> {
    fn view(self, storage: &[Vec<f32>]) -> Result<TensorView<'_, R>> {
        TensorView::view(&storage[self.0], self.1)
    }

    fn reshape<const S: usize>(self, shape: [usize; S]) -> Slot<S> {
        assert_eq!(
            self.1.iter().product::<usize>(),
            shape.iter().product::<usize>()
        );
        Slot(self.0, shape)
    }
}

struct Plan {
    storage: Vec<Vec<f32>>,
    kernels: Vec<(usize, Kernel)>,
    weights: Weights,
}

#[derive(Clone, Copy)]
enum Binary {
    Add,
    Sub,
    Mul,
}

impl Plan {
    fn data<const R: usize>(&mut self, shape: [usize; R], data: Vec<f32>) -> Slot<R> {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        let slot = Slot(self.storage.len(), shape);
        self.storage.push(data);
        slot
    }

    fn weight<const R: usize>(&mut self, name: &str, shape: [usize; R]) -> Slot<R> {
        let (actual, data) = self
            .weights
            .remove(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(actual, shape, "{name}");
        self.data(shape, data)
    }

    fn op<const R: usize>(
        &mut self,
        shape: [usize; R],
        f: impl FnMut(&[Vec<f32>], &mut [f32]) -> Result<()> + 'static,
    ) -> Slot<R> {
        let dst = self.data(shape, vec![0.; shape.iter().product()]);
        self.kernels.push((dst.0, Box::new(f)));
        dst
    }

    fn run(&mut self) -> Result<()> {
        for (dst, kernel) in &mut self.kernels {
            // Each kernel writes a fresh slot and reads only earlier slots.
            let (inputs, output) = self.storage.split_at_mut(*dst);
            kernel(inputs, &mut output[0])?;
        }
        Ok(())
    }

    fn unary<const R: usize>(&mut self, x: Slot<R>, op: Unary) -> Slot<R> {
        self.op(x.1, move |s, out| {
            x.view(s)?.unary_into(op, out)?;
            Ok(())
        })
    }

    fn binary<const R: usize, const S: usize>(
        &mut self,
        x: Slot<R>,
        y: Slot<S>,
        op: Binary,
    ) -> Slot<R> {
        self.op(x.1, move |s, out| {
            let (x, y) = (x.view(s)?, y.view(s)?.broadcast_to(x.1)?);
            match op {
                Binary::Add => x.add_into(&y, out)?,
                Binary::Sub => x.sub_into(&y, out)?,
                Binary::Mul => x.mul_into(&y, out)?,
            };
            Ok(())
        })
    }

    fn concat<const R: usize>(&mut self, x: Slot<R>, y: Slot<R>, axis: usize) -> Slot<R> {
        let mut shape = x.1;
        shape[axis] += y.1[axis];
        self.op(shape, move |s, out| {
            TensorView::concat_into(&[x.view(s)?, y.view(s)?], axis, out)?;
            Ok(())
        })
    }

    fn permute<const R: usize>(&mut self, x: Slot<R>, axes: [usize; R]) -> Slot<R> {
        self.op(axes.map(|i| x.1[i]), move |s, out| {
            x.view(s)?.permute(axes)?.copy_into(out)?;
            Ok(())
        })
    }

    fn linear(&mut self, x: Slot<2>, name: &str, width: usize, bias: bool) -> Slot<2> {
        let w = self.weight(&format!("{name}.weight"), [width, x.1[1]]);
        let y = self.op([x.1[0], width], move |s, out| {
            x.view(s)?.matmul_into(&w.view(s)?.transpose(), out)?;
            Ok(())
        });
        if bias {
            let b = self.weight(&format!("{name}.bias"), [width]);
            self.binary(y, b, Binary::Add)
        } else {
            y
        }
    }

    fn conv(
        &mut self,
        x: Slot<4>,
        name: &str,
        width: usize,
        kernel: usize,
        stride: usize,
    ) -> Slot<4> {
        let [n, c, h, w] = x.1;
        let filter = self.weight(&format!("{name}.weight"), [width, c, kernel, kernel]);
        let bias = self.weight(&format!("{name}.bias"), [width]);
        let params = Conv2d {
            stride: [stride; 2],
            padding: [kernel / 2; 2],
            ..Conv2d::default()
        };
        let y = self.op(
            [n, width, h.div_ceil(stride), w.div_ceil(stride)],
            move |s, out| {
                conv2d_into(&x.view(s)?, &filter.view(s)?, params, out)?;
                Ok(())
            },
        );
        self.binary(y, bias.reshape([1, width, 1, 1]), Binary::Add)
    }

    fn group_norm(&mut self, x: Slot<4>, name: &str, eps: f32) -> Slot<4> {
        let channels = [x.1[1]];
        let w = self.weight(&format!("{name}.weight"), channels);
        let b = self.weight(&format!("{name}.bias"), channels);
        self.op(x.1, move |s, out| {
            group_norm_into(&x.view(s)?, 32, &s[w.0], &s[b.0], eps, out)?;
            Ok(())
        })
    }

    fn layer_norm(&mut self, x: Slot<2>, name: &str) -> Slot<2> {
        let c = x.1[1];
        let w = self.weight(&format!("{name}.weight"), [c]);
        let b = self.weight(&format!("{name}.bias"), [c]);
        self.op(x.1, move |s, out| {
            for (row, dst) in s[x.0].chunks_exact(c).zip(out.chunks_exact_mut(c)) {
                layer_norm_into(row, &s[w.0], &s[b.0], 1e-5, dst)?;
            }
            Ok(())
        })
    }

    fn resnet(&mut self, x: Slot<4>, time: Slot<2>, name: &str, c: usize) -> Slot<4> {
        let y = self.group_norm(x, &format!("{name}.norm1"), 1e-5);
        let y = self.unary(y, Unary::Silu);
        let y = self.conv(y, &format!("{name}.conv1"), c, 3, 1);
        let time = self.linear(time, &format!("{name}.time_emb_proj"), c, true);
        let y = self.binary(y, time.reshape([1, c, 1, 1]), Binary::Add);
        let y = self.group_norm(y, &format!("{name}.norm2"), 1e-5);
        let y = self.unary(y, Unary::Silu);
        let y = self.conv(y, &format!("{name}.conv2"), c, 3, 1);
        let skip = if x.1[1] == c {
            x
        } else {
            self.conv(x, &format!("{name}.conv_shortcut"), c, 1, 1)
        };
        self.binary(y, skip, Binary::Add)
    }

    fn attention(&mut self, x: Slot<2>, context: Slot<2>, name: &str) -> Slot<2> {
        let [rows, c] = x.1;
        let (queries, keys) = (rows / 2, context.1[0] / 2);
        let (heads, dim) = (8, c / 8);
        let q = self.linear(x, &format!("{name}.to_q"), c, false);
        let k = self.linear(context, &format!("{name}.to_k"), c, false);
        let v = self.linear(context, &format!("{name}.to_v"), c, false);
        let mut scores = vec![0.; keys];
        let y = self.op([2, heads, queries, dim], move |s, out| {
            let heads = |slot: Slot<2>, len| {
                slot.reshape([2, len, heads, dim])
                    .view(s)?
                    .permute([0, 2, 1, 3])
            };
            scaled_dot_product_attention_into(
                &heads(q, queries)?,
                &heads(k, keys)?,
                &heads(v, keys)?,
                (dim as f32).sqrt().recip(),
                None,
                &mut scores,
                out,
            )?;
            Ok(())
        });
        let y = self.permute(y, [0, 2, 1, 3]).reshape([rows, c]);
        self.linear(y, &format!("{name}.to_out.0"), c, true)
    }

    fn transformer(&mut self, x: Slot<4>, text: Slot<2>, name: &str) -> Slot<4> {
        let [n, c, h, w] = x.1;
        let y = self.group_norm(x, &format!("{name}.norm"), 1e-6);
        let y = self.conv(y, &format!("{name}.proj_in"), c, 1, 1);
        let y = self.permute(y, [0, 2, 3, 1]).reshape([n * h * w, c]);
        let block = format!("{name}.transformer_blocks.0");
        let norm = self.layer_norm(y, &format!("{block}.norm1"));
        let attn = self.attention(norm, norm, &format!("{block}.attn1"));
        let y = self.binary(y, attn, Binary::Add);
        let norm = self.layer_norm(y, &format!("{block}.norm2"));
        let attn = self.attention(norm, text, &format!("{block}.attn2"));
        let y = self.binary(y, attn, Binary::Add);
        let norm = self.layer_norm(y, &format!("{block}.norm3"));
        let geglu = self.linear(norm, &format!("{block}.ff.net.0.proj"), c * 8, true);
        let hidden = self.op([n * h * w, c * 4], move |s, out| {
            geglu.view(s)?.narrow(1, 0, c * 4)?.copy_into(out)?;
            Ok(())
        });
        let gate = self.op(hidden.1, move |s, out| {
            geglu
                .view(s)?
                .narrow(1, c * 4, c * 4)?
                .unary_into(Unary::Gelu, out)?;
            Ok(())
        });
        let ff = self.binary(hidden, gate, Binary::Mul);
        let ff = self.linear(ff, &format!("{block}.ff.net.2"), c, true);
        let y = self.binary(y, ff, Binary::Add).reshape([n, h, w, c]);
        let y = self.permute(y, [0, 3, 1, 2]);
        let y = self.conv(y, &format!("{name}.proj_out"), c, 1, 1);
        self.binary(x, y, Binary::Add)
    }
}

pub(crate) struct Step {
    plan: Plan,
    outputs: [Slot<4>; 4],
}

impl Step {
    pub(crate) fn new(weights: Weights, latent: Vec<f32>, text: Vec<f32>) -> Self {
        let mut p = Plan {
            storage: Vec::new(),
            kernels: Vec::new(),
            weights,
        };
        let latent = p.data([1, 4, 6, 10], latent);
        let text = p.data([14, 32], text);
        let both = p.concat(latent, latent, 0);

        let indices = p.data([1, 16], (0..16).map(|i| i as f32).collect());
        let rate = p.data([], vec![-10000_f32.ln() / 16.]);
        let timestep = p.data([], vec![801.]);
        let frequencies = p.binary(indices, rate, Binary::Mul);
        let frequencies = p.unary(frequencies, Unary::Exp);
        let angles = p.binary(frequencies, timestep, Binary::Mul);
        let cos = p.unary(angles, Unary::Cos);
        let sin = p.unary(angles, Unary::Sin);
        let time = p.concat(cos, sin, 1);
        let time = p.linear(time, "time_embedding.linear_1", 128, true);
        let time = p.unary(time, Unary::Silu);
        let time = p.linear(time, "time_embedding.linear_2", 128, true);
        let time = p.unary(time, Unary::Silu);

        let mut x = p.conv(both, "conv_in", 32, 3, 1);
        let mut skips = vec![x];
        for (i, c) in [32, 64].into_iter().enumerate() {
            for j in 0..2 {
                x = p.resnet(x, time, &format!("down_blocks.{i}.resnets.{j}"), c);
                if i == 1 {
                    x = p.transformer(x, text, &format!("down_blocks.{i}.attentions.{j}"));
                }
                skips.push(x);
            }
            if i == 0 {
                x = p.conv(x, "down_blocks.0.downsamplers.0.conv", c, 3, 2);
                skips.push(x);
            }
        }
        x = p.resnet(x, time, "mid_block.resnets.0", 64);
        x = p.transformer(x, text, "mid_block.attentions.0");
        x = p.resnet(x, time, "mid_block.resnets.1", 64);
        for (i, c) in [64, 32].into_iter().enumerate() {
            for j in 0..3 {
                x = p.concat(x, skips.pop().unwrap(), 1);
                x = p.resnet(x, time, &format!("up_blocks.{i}.resnets.{j}"), c);
                if i == 0 {
                    x = p.transformer(x, text, &format!("up_blocks.{i}.attentions.{j}"));
                }
            }
            if i == 0 {
                x = p.op([2, c, 6, 10], move |s, out| {
                    x.view(s)?.resize_nearest2d_into([6, 10], out)?;
                    Ok(())
                });
                x = p.conv(x, "up_blocks.0.upsamplers.0.conv", c, 3, 1);
            }
        }
        assert!(skips.is_empty());
        let x = p.group_norm(x, "conv_norm_out", 1e-5);
        let x = p.unary(x, Unary::Silu);
        let x = p.conv(x, "conv_out", 4, 3, 1);
        let [u, c] = [0, 1].map(|batch| {
            p.op(latent.1, move |s, out| {
                x.view(s)?.narrow(0, batch, 1)?.copy_into(out)?;
                Ok(())
            })
        });
        let scale = p.data([], vec![3.5]);
        let delta = p.binary(c, u, Binary::Sub);
        let delta = p.binary(delta, scale, Binary::Mul);
        let guided = p.binary(u, delta, Binary::Add);

        // Fresh first PNDM step at 801 → 601; no multistep history.
        let (a, b) = (0.036546495_f32, 0.15981632_f32);
        let denom = a * (1. - b).sqrt() + (a * (1. - a) * b).sqrt();
        let latent_scale = p.data([], vec![(b / a).sqrt()]);
        let noise_scale = p.data([], vec![(b - a) / denom]);
        let x = p.binary(latent, latent_scale, Binary::Mul);
        let noise = p.binary(guided, noise_scale, Binary::Mul);
        let next = p.binary(x, noise, Binary::Sub);
        assert!(
            p.weights.is_empty(),
            "unused checkpoint weights: {:?}",
            p.weights.keys()
        );
        Self {
            plan: p,
            outputs: [u, c, guided, next],
        }
    }

    pub(crate) fn run(&mut self) -> Result<[&[f32]; 4]> {
        self.plan.run()?;
        Ok(self
            .outputs
            .map(|slot| self.plan.storage[slot.0].as_slice()))
    }
}
