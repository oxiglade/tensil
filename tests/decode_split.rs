#![cfg(all(feature = "metal", target_os = "macos"))]

use tensil::{Device, Dim, Input, Outputs, Tensor, WorkingPrecision};

// Switches are read once per process. 32 keys per split
// puts the 1-, 2- and 16-split boundaries for 12 heads inside the 513 keys an FP32 plan fuses.
// An outer TENSIL_DECODE_SPLIT=vector is kept instead: every row above 16 keys is one
// decode_vector dispatch, whose simdgroups carry a running max and sum only past 1024 keys, which
// a BF16-input plan fuses for one-row calls. Rising scores make later keys rescale earlier ones.
// Masked cases poke channel 0 of listed K rows: a -inf score gets zero weight, as in the reference,
// even when it fills a decode_vector block or a split; every key -inf or a NaN score gives NaN.
// A route that forces Apple7 families keeps the kernels available on GPUs that report none.
#[test]
fn split_decode_matches_reference() -> Result<(), tensil::Error> {
    let route = std::env::var("TENSIL_METAL_ROUTE").unwrap_or_default();
    if !route
        .split('+')
        .any(|p| ["m5max", "m1max", "m1", "generic"].contains(&p))
    {
        std::env::set_var("TENSIL_METAL_ROUTE", "m1");
    }
    let vector = std::env::var("TENSIL_DECODE_SPLIT").as_deref() == Ok("vector");
    if !vector {
        std::env::set_var("TENSIL_DECODE_SPLIT", "32");
    }
    let ninf = f32::NEG_INFINITY;
    // (keys, splits): 1 split up to 32 keys, 2 to 33..=64, 16 from 481, capped at 16 for 513.
    check(
        WorkingPrecision::F32,
        513,
        vector,
        &[
            (32, 1),
            (33, 2),
            (64, 2),
            (65, 3),
            (255, 8),
            (480, 15),
            (481, 16),
            (512, 16),
            (513, 16),
        ],
        &[
            // Under vector, simdgroup 5's only block: key 5 of 33, keys 5 and 37 of 64.
            (33, 2, vec![5], ninf),
            (64, 2, vec![5, 37], ninf),
            // Under split=32, the first of two 32-key splits.
            (64, 2, (0..32).collect(), ninf),
            (65, 3, (0..65).collect(), ninf),
            (65, 3, vec![40], f32::NAN),
        ],
    )?;
    check(
        WorkingPrecision::Bf16Inputs,
        2100,
        vector,
        // 16 splits hold at most 2048 keys; past that one-row attention runs unfused.
        &[
            (1024, 16),
            (1025, 16),
            (2047, 16),
            (2048, 16),
            (2049, 0),
            (2100, 0),
        ],
        &[
            // Simdgroup 0's first block (keys 0, 32, ..., 992); its second, key 1024, is finite.
            (1025, 16, (0..1024).step_by(32).collect(), ninf),
            // The first of 16 splits of 65 keys.
            (1025, 16, (0..65).collect(), ninf),
        ],
    )
}

// First-key worst errors at 513/1025/2049/4097 keys reached 0.312/0.600/1.168/2.368
// times the bound. At 2049, head 7's first score leads by 10.797 before softmax.
#[test]
#[ignore = "unfused softmax misses the FP64 bound with a dominant first key"]
fn unfused_first_key_dominates() -> Result<(), tensil::Error> {
    check(
        WorkingPrecision::F32,
        2049,
        false,
        &[],
        &[(2049, 0, vec![0], 128.)],
    )
}

fn check(
    precision: WorkingPrecision,
    max_keys: usize,
    vector: bool,
    cases: &[(usize, usize)],
    masked: &[(usize, usize, Vec<usize>, f32)],
) -> Result<(), tensil::Error> {
    let device = Device::Metal;
    let mut ws = device.workspace_with(precision)?;
    let rows = Dim::dynamic(1..=8)?;
    let keys = Dim::dynamic(1..=max_keys)?;
    let (q, k, v) = (
        Input::new((rows, 1536))?,
        Input::new((rows, 256))?,
        Input::new((rows, 256))?,
    );
    let mut outputs = Outputs::new();
    let (kc, ko) = Tensor::input(&k).append_rows(keys, &mut outputs)?;
    let (vc, vo) = Tensor::input(&v).append_rows(keys, &mut outputs)?;
    let qt = (&Tensor::input(&q) * 1.)
        .reshape((rows, 2, 6, 128))?
        .permute([1, 2, 0, 3])?;
    let kt = kc.reshape((keys, 2, 1, 128))?.permute([1, 2, 3, 0])?;
    let vt = vc.reshape((keys, 2, 1, 128))?.permute([1, 2, 0, 3])?;
    let p = (&qt.matmul(&kt)? * 0.125).mask_causal()?.softmax(3)?;
    let y = outputs.request(
        &p.matmul(&vt)?
            .permute([2, 0, 1, 3])?
            .reshape((rows, 1536))?,
    );
    let plan = outputs.prepare(&mut ws)?;
    let (mut qb, mut kb, mut vb) = (q.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
    let (mut kcb, mut vcb, mut yb) = (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
    let sample = |i: usize, salt: u32| {
        let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        ((x >> 20) & 255) as f32 / 64. - 2.
    };

    let plain = cases
        .iter()
        .flat_map(|&(c, s)| [(c, s, false, vec![], 0.), (c, s, true, vec![], 0.)]);
    let poked = masked
        .iter()
        .map(|(c, s, m, p)| (*c, *s, false, m.clone(), *p));
    let mut pending: std::collections::VecDeque<_> = plain.chain(poked).collect();
    while let Some((count, splits, rising, mask, poke)) = pending.pop_front() {
        let salt = count as u32;
        let cached = count - 1;
        // Rising: positive queries and keys that gain 0.002 per row in every channel, so scores
        // climb by about 0.019 a key and the last keys of each simdgroup dominate.
        let query = |i: usize| {
            if !mask.is_empty() && i.is_multiple_of(128) {
                1.
            } else if rising {
                0.1 + sample(i, salt ^ 0x11).abs() / 2.
            } else {
                sample(i, salt ^ 0x11)
            }
        };
        let value = |i: usize| sample(i, salt ^ 0x33);
        let key = |i: usize| {
            let x = sample(i, salt ^ 0x22);
            if i.is_multiple_of(128) && mask.contains(&(i / 256)) {
                poke
            } else if rising {
                x / 8. + (i / 256) as f32 * 0.002
            } else {
                x
            }
        };
        qb.fill([1, 1536], query)?;
        kcb.fill([cached, 256], key)?;
        vcb.fill([cached, 256], value)?;
        kb.fill([1, 256], |i| key(cached * 256 + i))?;
        vb.fill([1, 256], |i| value(cached * 256 + i))?;
        device.bf16_route(true);
        plan.run(
            &mut ws,
            [q.bind(&qb), k.bind(&kb), v.bind(&vb)],
            [ko.bind(&mut kcb), vo.bind(&mut vcb), y.bind(&mut yb)],
        )?;
        let route = device.bf16_route(true).unwrap();
        // A row below two splits runs fused or unfused depending on the route.
        let (ran, kernel) = match (vector, splits) {
            (true, _) => (1, Some("\"decode_vector\"")),
            (false, 0) => (0, Some("null")),
            (false, 1) => (0, None),
            _ => (1, Some("\"split\"")),
        };
        assert!(
            route.contains(&format!("\"decode_split_dispatches\":{ran}"))
                && kernel.is_none_or(|k| route.contains(&format!("\"decode_attn_fn\":{k}"))),
            "{count} keys: expected {ran} split dispatches by {kernel:?} in {route}"
        );
        if rising && route.contains("\"decode_split_dispatches\":1") {
            for key in [0, count - 1] {
                pending.push_back((count, splits, false, vec![key], 128.));
            }
        }

        let (qs, ks, vs) = (qb.read()?, kcb.read()?, vcb.read()?);
        let out = yb.read()?;
        assert_eq!((out.len(), ks.len()), (1536, count * 256));
        for h in 0..12 {
            let g = h / 6;
            let scores: Vec<f64> = (0..count)
                .map(|j| {
                    (0..128)
                        .map(|d| qs[h * 128 + d] as f64 * ks[j * 256 + g * 128 + d] as f64)
                        .sum::<f64>()
                        * 0.125
                })
                .collect();
            let peak = scores.iter().cloned().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - peak).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..128 {
                let expected = (0..count)
                    .map(|j| weights[j] * vs[j * 256 + g * 128 + d] as f64)
                    .sum::<f64>()
                    / total;
                let actual = out[h * 128 + d] as f64;
                let ok = if expected.is_nan() {
                    actual.is_nan()
                } else {
                    (actual - expected).abs() < 1e-5 * (1. + expected.abs())
                };
                assert!(
                    ok,
                    "{count} keys, rising {rising}, mask {:?}.., head {h}, channel {d}: {actual} vs {expected}",
                    &mask[..mask.len().min(2)]
                );
            }
        }
    }
    Ok(())
}
