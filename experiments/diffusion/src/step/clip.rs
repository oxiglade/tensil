use super::{Linear, Model, Tensor};
use std::path::Path;
use tensil::{Device, Dim, Error, Input, Outputs};

pub(super) fn fixture<const N: usize>(prefix: &str) -> crate::Result<(Model, [[u32; N]; 2])> {
    let model = Model(crate::weights(Path::new(&format!(
        "target/{prefix}clip.safetensors"
    )))?);
    let rows: [Vec<u32>; 2] =
        serde_json::from_slice(&std::fs::read(format!("target/{prefix}clip-ids.json"))?)?;
    Ok((model, rows.map(|row| row.try_into().unwrap())))
}

pub(super) fn encode(model: &mut Model, ids: &Input<2, u32>) -> super::Result<Tensor<3>> {
    let n = ids.dims()[1];
    let table = Linear::dense(
        [1000, 32],
        model.take("text_model.embeddings.token_embedding.weight", [1000, 32]),
    )?;
    let positions = model.weight("text_model.embeddings.position_embedding.weight", [77, 32])?;
    let positions = if n == 77.into() {
        positions
    } else {
        positions.narrow(0, 0, n)?
    };
    let mut x = Tensor::input(ids).embedding(&table)?.add(&positions)?;
    for i in 0..5 {
        x = encoder_layer(model, &x, &format!("text_model.encoder.layers.{i}"), 4, 37)?;
    }
    model.layer_norm(&x, "text_model.final_layer_norm")
}

pub(super) fn encoder_layer(
    model: &mut Model,
    x: &Tensor<3>,
    layer: &str,
    count: usize,
    intermediate: usize,
) -> super::Result<Tensor<3>> {
    let width = x.dims()[2].max();
    let dim = width / count;
    let h = model.layer_norm(x, &format!("{layer}.layer_norm1"))?;
    let mut heads = |name| {
        model
            .linear(&h, &format!("{layer}.self_attn.{name}_proj"), width, true)?
            .unflatten::<4>(2, [count, dim])?
            .swap_axes(1, 2)
    };
    let query = &heads("q")? * (dim as f32).sqrt().recip();
    let context = query
        .matmul(&heads("k")?.swap_axes(2, 3)?)?
        .mask_causal()?
        .softmax(3)?
        .matmul(&heads("v")?)?
        .swap_axes(1, 2)?
        .flatten(2..=3)?;
    let x = x.add(&model.linear(
        &context,
        &format!("{layer}.self_attn.out_proj"),
        width,
        true,
    )?)?;
    let h = model.layer_norm(&x, &format!("{layer}.layer_norm2"))?;
    let y = model.linear(&h, &format!("{layer}.mlp.fc1"), intermediate, true)?;
    let quick_gelu = y.mul(&(&y * 1.702).sigmoid())?;
    x.add(&model.linear(&quick_gelu, &format!("{layer}.mlp.fc2"), width, true)?)
}

#[test]
fn layer_preserves_live_dimensions() -> crate::Result<()> {
    let mut model = Model(Default::default());
    let mut zeros = |name: &str, dims: &[usize]| {
        model.0.insert(
            name.into(),
            (dims.to_vec(), vec![0.; dims.iter().product()]),
        );
    };
    zeros("text_model.embeddings.token_embedding.weight", &[1000, 32]);
    zeros("text_model.embeddings.position_embedding.weight", &[77, 32]);
    for kind in ["weight", "bias"] {
        zeros(&format!("text_model.final_layer_norm.{kind}"), &[32]);
    }
    for i in 0..5 {
        for (name, shape) in [
            ("layer_norm1", &[32][..]),
            ("layer_norm2", &[32]),
            ("self_attn.q_proj", &[32, 32]),
            ("self_attn.k_proj", &[32, 32]),
            ("self_attn.v_proj", &[32, 32]),
            ("self_attn.out_proj", &[32, 32]),
            ("mlp.fc1", &[37, 32]),
            ("mlp.fc2", &[32, 37]),
        ] {
            let prefix = format!("text_model.encoder.layers.{i}.{name}");
            zeros(&format!("{prefix}.weight"), shape);
            zeros(&format!("{prefix}.bias"), &shape[..1]);
        }
    }
    let batch = Dim::dynamic(1..=2)?;
    let tokens = Dim::dynamic(1..=5)?;
    let layer = |width: Dim, heads| {
        let x = Tensor::input(&Input::new((batch, tokens, width))?);
        encoder_layer(
            &mut Model(model.0.clone()),
            &x,
            "text_model.encoder.layers.0",
            heads,
            37,
        )
    };
    assert_eq!(layer(32.into(), 4)?.dims(), [batch, tokens, 32.into()]);
    assert!(matches!(layer(32.into(), 3), Err(Error::Invalid(_))));
    assert!(matches!(
        layer(Dim::dynamic(1..=32)?, 4),
        Err(Error::Shape { .. })
    ));

    let ids = Input::new((batch, Dim::dynamic(1..=78)?))?;
    assert!(matches!(
        encode(&mut Model(model.0.clone()), &ids),
        Err(Error::Invalid(_))
    ));
    for n in [5.into(), tokens, Dim::dynamic(1..=77)?] {
        let ids = Input::new((batch, n))?;
        let encoded = encode(&mut Model(model.0.clone()), &ids)?;
        assert_eq!(encoded.dims(), [batch, n, 32.into()]);
    }
    Ok(())
}

#[test]
#[ignore = "run generate_clip.py in the optional Transformers 4.57.3 environment first"]
fn clip_hidden_states() -> crate::Result<()> {
    check_clip::<7>(Device::Scalar)
}

#[test]
#[ignore = "requires generate_clip.py --prompt"]
fn prompt_hidden_states() -> crate::Result<()> {
    check_clip::<77>(Device::Scalar)
}

pub(super) fn check_clip<const N: usize>(device: Device) -> crate::Result<()> {
    let (prefix, limit) = if N == 77 {
        ("prompt-", 7.3e-6)
    } else {
        ("", 5e-6)
    };
    let (mut model, batch) = fixture::<N>(prefix)?;
    let ids = Input::<2, u32>::new([2, N])?;
    let mut outputs = Outputs::new();
    let out = outputs.request(&encode(&mut model, &ids)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut tokens = ids.reserve(device)?;
    let mut dst = out.reserve(device)?;
    let mut run = |batch: [[u32; N]; 2]| -> crate::Result<Vec<f32>> {
        tokens.fill([2, N], |i| batch[i / N][i % N])?;
        let before = crate::ALLOCS.get();
        plan.run(&mut ws, [ids.bind(&tokens)], [out.bind(&mut dst)])?;
        let values = dst.read()?;
        assert_eq!(crate::ALLOCS.get(), before);
        Ok(values.to_vec())
    };
    let mut check = |name, actual: &[f32], matches| {
        let expected = model.take(name, [2, N, 32]);
        assert_eq!(actual.len(), expected.len());
        let mut error = 0f32;
        for (&a, b) in actual.iter().zip(expected) {
            let diff = (a - b).abs();
            assert!(diff.is_finite(), "{name}");
            error = error.max(diff);
        }
        println!("{prefix}{name}: max_abs={error:e}");
        assert_eq!(error <= limit, matches, "{name}: {error}");
    };
    let original = run(batch)?;
    check("original", &original, true);
    super::device::snapshot(device, &format!("{N}.clip.original"), &original)?;
    check("unmasked", &original, false);
    check("gelu", &original, false);
    let same_bits = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits()))
    };
    let mut changes = vec![("last", N - 1), ("first", 0)];
    if N == 77 {
        assert_eq!(batch[0][0], 0);
        assert!(batch[0][1..].iter().all(|&id| id == 1));
        assert!(batch[1][..40].contains(&1) && batch[1][40] == 1);
        changes.push(("pad", 40));
    }
    for (name, pos) in changes {
        let mut changed = batch;
        changed[1][pos] = 999;
        let result = run(changed)?;
        check(name, &result, true);
        super::device::snapshot(device, &format!("{N}.clip.{name}"), &result)?;
        for (i, (a, b)) in original.chunks(32).zip(result.chunks(32)).enumerate() {
            assert_eq!(same_bits(a, b), i < N + pos, "{name} position {i}");
        }
        assert!(same_bits(&original, &run(batch)?));
    }
    assert!(model.0.is_empty());
    Ok(())
}
