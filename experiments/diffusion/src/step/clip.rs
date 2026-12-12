use super::{Linear, Model, Tensor};
use std::path::Path;
use tensil::{Device, Input, Outputs};

pub(super) fn encode(model: &mut Model, ids: &Input<2, u32>) -> super::Result<Tensor<3>> {
    let table = Linear::dense(
        [1000, 32],
        model.take("text_model.embeddings.token_embedding.weight", [1000, 32]),
    )?;
    let positions = model.weight("text_model.embeddings.position_embedding.weight", [77, 32])?;
    let mut x = Tensor::input(ids)
        .embedding(&table)?
        .add(&positions.narrow(0, 0, 7)?)?;
    for i in 0..5 {
        let layer = format!("text_model.encoder.layers.{i}");
        let h = model.layer_norm(&x, &format!("{layer}.layer_norm1"))?;
        let mut heads = |name| {
            model
                .linear(&h, &format!("{layer}.self_attn.{name}_proj"), 32, true)?
                .reshape([2, 7, 4, 8])?
                .permute([0, 2, 1, 3])
        };
        let query = &heads("q")? * 8f32.sqrt().recip();
        let context = query
            .matmul(&heads("k")?.permute([0, 1, 3, 2])?)?
            .mask_causal()?
            .softmax(3)?
            .matmul(&heads("v")?)?
            .permute([0, 2, 1, 3])?
            .reshape([2, 7, 32])?;
        x = x.add(&model.linear(&context, &format!("{layer}.self_attn.out_proj"), 32, true)?)?;
        let h = model.layer_norm(&x, &format!("{layer}.layer_norm2"))?;
        let y = model.linear(&h, &format!("{layer}.mlp.fc1"), 37, true)?;
        let quick_gelu = y.mul(&(&y * 1.702).sigmoid())?;
        x = x.add(&model.linear(&quick_gelu, &format!("{layer}.mlp.fc2"), 32, true)?)?;
    }
    model.layer_norm(&x, "text_model.final_layer_norm")
}

#[test]
#[ignore = "run generate_clip.py in the optional Transformers 4.57.3 environment first"]
fn clip_hidden_states() -> crate::Result<()> {
    let mut model = Model(crate::weights(Path::new("target/clip.safetensors"))?);
    let ids = Input::<2, u32>::new([2, 7])?;
    let mut outputs = Outputs::new();
    let out = outputs.request(&encode(&mut model, &ids)?);
    let device = Device::Scalar;
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut tokens = ids.reserve(device)?;
    let mut dst = out.reserve(device)?;
    let batch: [[u32; 7]; 2] = serde_json::from_slice(&std::fs::read("target/clip-ids.json")?)?;
    let mut run = |batch: [[u32; 7]; 2]| -> crate::Result<Vec<f32>> {
        tokens.fill([2, 7], |i| batch[i / 7][i % 7])?;
        let before = crate::ALLOCS.get();
        plan.run(&mut ws, [ids.bind(&tokens)], [out.bind(&mut dst)])?;
        let values = dst.read()?;
        assert_eq!(crate::ALLOCS.get(), before);
        Ok(values.to_vec())
    };
    let mut check = |name, actual: &[f32], matches| {
        let expected = model.take(name, [2, 7, 32]);
        assert_eq!(actual.len(), expected.len());
        let mut error = 0f32;
        for (&a, b) in actual.iter().zip(expected) {
            let diff = (a - b).abs();
            assert!(diff.is_finite(), "{name}");
            error = error.max(diff);
        }
        println!("{name}: max_abs={error:e}");
        assert_eq!(error <= 5e-6, matches, "{name}: {error}");
    };
    let original = run(batch)?;
    check("original", &original, true);
    check("unmasked", &original, false);
    check("gelu", &original, false);
    let same_bits = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits()))
    };
    for (name, pos) in [("last", 6), ("first", 0)] {
        let mut changed = batch;
        changed[1][pos] = 999;
        let result = run(changed)?;
        check(name, &result, true);
        for (i, (a, b)) in original.chunks(32).zip(result.chunks(32)).enumerate() {
            assert_eq!(same_bits(a, b), i < 7 + pos, "{name} position {i}");
        }
        assert!(same_bits(&original, &run(batch)?));
    }
    assert!(model.0.is_empty());
    Ok(())
}
