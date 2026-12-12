use super::{Linear, Model, Tensor};
use std::path::Path;
use tensil::{Device, Input, Outputs};

#[test]
#[ignore = "requires generate_clip.py fixtures"]
fn clip_hidden_states() -> crate::Result<()> {
    let mut model = Model(crate::weights(Path::new("target/clip.safetensors"))?);
    let ids = Input::<2, u32>::new([2, 7])?;
    let table = Linear::dense(
        [1000, 32],
        model.take("text_model.embeddings.token_embedding.weight", [1000, 32]),
    )?;
    let positions = model.weight("text_model.embeddings.position_embedding.weight", [77, 32])?;
    let mut x = Tensor::input(&ids)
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
    let mut outputs = Outputs::new();
    let out = outputs.request(&model.layer_norm(&x, "text_model.final_layer_norm")?);
    let device = Device::Scalar;
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut tokens = ids.reserve(device)?;
    let mut dst = out.reserve(device)?;
    let mut run = |last| -> crate::Result<Vec<f32>> {
        tokens.fill([2, 7], |i| {
            [0, 2, 1, 1, 1, 1, 1, 0, 41, 83, 41, 6, 117, last][i]
        })?;
        plan.run(&mut ws, [ids.bind(&tokens)], [out.bind(&mut dst)])?;
        let actual = dst.read()?.to_vec();
        let expected = model.take(&format!("hidden.{last}"), [2, 7, 32]);
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() <= 2e-5, "last={last} [{i}]: {a} vs {b}");
        }
        Ok(actual)
    };
    let original = run(2)?;
    let changed = run(999)?;
    let last = 13 * 32;
    assert_eq!(original[..last], changed[..last]);
    assert_ne!(original[last..], changed[last..]);
    assert!(model.0.is_empty());
    Ok(())
}
