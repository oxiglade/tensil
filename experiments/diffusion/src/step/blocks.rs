use super::{Model, Tensor};
use crate::{weights, Result, ALLOCS};
use std::path::Path;
use std::process::Command;
use tensil::{Device, Dim, Error, Input, Outputs};

#[test]
fn attention_preserves_live_dimensions() -> Result<()> {
    let batch = Dim::dynamic(1..=2)?;
    let queries = Dim::dynamic(1..=3)?;
    let keys = Dim::dynamic(1..=5)?;
    let attention = |b: Dim, context_batch: Dim, width: usize| {
        let mut model = Model(Default::default());
        for (name, input) in [
            ("to_q", width),
            ("to_k", 6),
            ("to_v", 6),
            ("to_out.0", width),
        ] {
            model.0.insert(
                format!("a.{name}.weight"),
                (vec![width, input], vec![0.; width * input]),
            );
        }
        model
            .0
            .insert("a.to_out.0.bias".into(), (vec![width], vec![0.; width]));
        let x = Tensor::input(&Input::new((b, queries, width))?);
        let ctx = Tensor::input(&Input::new((context_batch, keys, 6))?);
        model.attention(&x, &ctx, "a")
    };
    for b in [batch, 1.into()] {
        assert_eq!(attention(b, b, 16)?.dims(), [b, queries, 16.into()]);
    }
    for (a, b) in [
        (2.into(), 1.into()),
        (1.into(), 2.into()),
        (batch, 1.into()),
        (1.into(), batch),
        (batch, Dim::dynamic(1..=2)?),
    ] {
        assert!(matches!(
            attention(a, b, 16),
            Err(Error::Shape { axis: 0, .. })
        ));
    }
    assert!(matches!(
        attention(batch, batch, 17),
        Err(Error::Invalid(_))
    ));
    Ok(())
}

#[test]
#[ignore = "requires generate_attention.py and over 2 GiB of scratch"]
fn self_attention_4096() -> Result<()> {
    let rows = 2 * 8 * 4096;
    check(
        "target/attention.safetensors",
        b"b5a11b76091cb1aaadbd310795272d8c967383e38de7065d7848a818acc21671",
        [("input", [2, 4096, 320])],
        4 * (2 * rows * 4096 + 2 * 4096 * 320),
        |model, [x]| model.attention(&x, &x, "attn"),
    )
}

#[test]
#[ignore = "requires generate_attention.py"]
fn cross_attention_4096() -> Result<()> {
    let rows = 2 * 8 * 4096;
    check(
        "target/cross.safetensors",
        b"92a19a1624ad9fa53aac36611c54d3d754ccb2b78f39299da4c296d155ea2aec",
        [("input", [2, 4096, 320]), ("context", [2, 77, 768])],
        4 * (2 * rows * 77 + rows),
        |model, [x, ctx]| model.attention(&x, &ctx, "attn"),
    )
}

#[test]
#[ignore = "requires generate_group_norm.py"]
fn transformer_group_norm() -> Result<()> {
    check(
        "target/group_norm.safetensors",
        b"bef994e2a53bc90a41bf582f04a8fcf45698276ddd4eed273cabb5027768cae5",
        [("input", [2, 320, 64, 64])],
        4 * 3 * 2 * 320 * 64 * 64,
        |model, [x]| model.group_norm(&x, "norm", 1e-6),
    )
}

#[test]
#[ignore = "requires generate_downsample.py"]
fn downsample() -> Result<()> {
    check(
        "target/downsample.safetensors",
        b"585b4937ff18303080f2dffe6d053367f839b1b56aee366b30314587344001ab",
        [("input", [2, 320, 64, 64])],
        4 * 2 * 2 * 320 * 32 * 32,
        |model, [x]| model.conv(&x, "conv", 320, 3, 2),
    )
}

#[test]
#[ignore = "requires generate_downsample.py"]
fn downsample_odd() -> Result<()> {
    check(
        "target/downsample_odd.safetensors",
        b"4ebd7362883a8b68a211703cd9bbdb8819fdb0dc492752ef42112b375e870eb5",
        [("input", [1, 4, 5, 9])],
        4 * 4 * 3 * 5,
        |model, [x]| model.conv(&x, "conv", 4, 3, 2),
    )
}

#[test]
#[ignore = "requires generate_clip_layer.py"]
fn clip_layer() -> Result<()> {
    check(
        "target/clip_layer.safetensors",
        b"07763b3942b95d8b5592e170814372a85760d346816acbebda102709790a17cb",
        [("input", [2, 77, 768])],
        4 * 154 * (3 * 3072 + 768),
        |model, [x]| super::clip::encoder_layer(model, &x, "layer", 12, 3072),
    )
}

fn fixture(path: &str, digest: &[u8; 64]) -> Result<Model> {
    let path = Path::new(path);
    let hash = Command::new("shasum")
        .args(["-a", "256"])
        .arg(path)
        .output()?;
    assert!(hash.status.success());
    assert_eq!(&hash.stdout[..64], digest);
    Ok(Model(weights(path)?))
}

fn four_stages(flags: [bool; 4]) -> Result<()> {
    let mut model = fixture(
        "target/stages.safetensors",
        b"78650262c6af0ff3c6fa429ae817bc20f22130643c9164fc589033c4d611c0bf",
    )?;
    let expected = model.take("output", [3, 4, 8, 16]);
    let limits = model.take("limit", [3]);
    assert!(limits.iter().all(|v| v.is_finite() && *v > 0.0));
    let latent = model.weight("latent", [1, 4, 8, 16])?;
    let text = model.weight("text", [2, 11, 48])?;
    let timestep = Input::new([1])?;
    let widths = [64, 128, 256, 256];
    let stages = std::array::from_fn::<_, 4, _>(|i| (widths[i], flags[i]));
    let mut outputs = Outputs::new();
    let [u, c, g] =
        super::predictions(model.0, &stages, &latent, &text, &Tensor::input(&timestep))?
            .map(|x| outputs.request(&x));
    let device = Device::Scalar;
    let mut plan = outputs.prepare_in(device.workspace()?)?;
    let mut t = timestep.reserve(device)?;
    t.fill([1], |_| 801.)?;
    let mut a = u.reserve(device)?;
    let mut b = c.reserve(device)?;
    let mut y = g.reserve(device)?;
    let before = ALLOCS.get();
    plan.run(
        [timestep.bind(&t)],
        [u.bind(&mut a), c.bind(&mut b), g.bind(&mut y)],
    )?;
    assert_eq!(ALLOCS.get(), before);
    for (i, mut buf) in [a, b, y].into_iter().enumerate() {
        let actual = buf.read()?;
        assert_eq!(actual.len(), 512);
        let mut worst = 0.0f32;
        for (j, &v) in actual.iter().enumerate() {
            let error = (v - expected[i * 512 + j]).abs();
            assert!(error.is_finite());
            worst = worst.max(error);
        }
        println!("output {i} max_abs={worst:e} limit={:e}", limits[i]);
        assert!(worst <= limits[i]);
    }
    Ok(())
}

#[test]
#[ignore = "requires generate_stages.py"]
fn four_stage_unet() -> Result<()> {
    four_stages([true, true, true, false])
}

#[test]
#[ignore = "requires generate_stages.py"]
#[should_panic(expected = "missing down_blocks.3.attentions.0.norm.weight")]
fn reversed_attention_flags() {
    four_stages([false, true, true, true]).unwrap();
}

fn check<const R: usize, const N: usize>(
    path: &str,
    digest: &[u8; 64],
    inputs: [(&str, [usize; R]); N],
    scratch: usize,
    build: impl FnOnce(&mut Model, [Tensor<R>; N]) -> super::Result<Tensor<R>>,
) -> Result<()> {
    let mut model = fixture(path, digest)?;
    let (_, limits) = model.0.remove("limit").unwrap();
    assert!(limits.iter().all(|v| v.is_finite() && *v > 0.0));
    let device = Device::Scalar;
    let mut buffers = Vec::new();
    for (name, dims) in inputs {
        let input = Input::new(dims)?;
        let direct = input.reserve(device)?;
        let copied = input.reserve(device)?;
        buffers.push((input, model.take(name, dims), direct, copied));
    }
    let y = build(
        &mut model,
        std::array::from_fn(|i| Tensor::input(&buffers[i].0)),
    )?;
    let shape = y.dims().map(|d| d.max());
    let expected = model.take("output", shape);
    let prepare = |limit| {
        let mut outputs = Outputs::new().with_scratch_limit(limit);
        let result = outputs.request(&y);
        let plan = outputs.prepare_in(device.workspace()?)?;
        Ok::<_, Error>((plan, result))
    };
    assert_eq!(
        prepare(scratch - 1).err(),
        Some(Error::Capacity {
            needed: scratch,
            available: scratch - 1
        })
    );
    let (mut plan, result) = prepare(scratch)?;
    let mut output = result.reserve(device)?;
    let mut replay = result.reserve(device)?;
    let before = ALLOCS.get();
    for ((_, dims), (_, values, direct, _)) in inputs.iter().zip(&mut buffers) {
        direct.fill(*dims, |i| values[i])?;
    }
    output.fill(shape, |_| f32::NAN)?;
    let bindings = std::array::from_fn::<_, N, _>(|i| buffers[i].0.bind(&buffers[i].2));
    plan.run(bindings, [result.bind(&mut output)])?;
    for ((_, dims), (_, _, direct, copied)) in inputs.iter().zip(&mut buffers) {
        let source = direct.read()?;
        copied.fill(*dims, |i| source[i])?;
        direct.fill(*dims, |_| f32::NAN)?;
    }
    replay.fill(shape, |_| f32::INFINITY)?;
    let bindings = std::array::from_fn::<_, N, _>(|i| buffers[i].0.bind(&buffers[i].3));
    plan.run(bindings, [result.bind(&mut replay)])?;
    let actual = output.read()?;
    let repeated = replay.read()?;
    assert_eq!(ALLOCS.get(), before);
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.len(), repeated.len());
    assert_eq!(actual.len() % limits.len(), 0);
    let group_size = actual.len() / limits.len();
    let mut worst = (0, 0.0f32);
    let mut max_ratio = 0.0f32;
    for (i, &v) in actual.iter().enumerate() {
        assert!(v.is_finite() && expected[i].is_finite());
        assert_eq!(v.to_bits(), repeated[i].to_bits(), "replay {i}");
        let error = (v - expected[i]).abs();
        let limit = limits[i / group_size];
        assert!(error <= limit, "element {i}: {error:e} exceeds {limit:e}");
        max_ratio = max_ratio.max(error / limit);
        if error > worst.1 {
            worst = (i, error);
        }
    }
    println!(
        "max_abs={:e} at {} max_ratio={max_ratio} scratch={scratch}",
        worst.1, worst.0
    );
    Ok(())
}
