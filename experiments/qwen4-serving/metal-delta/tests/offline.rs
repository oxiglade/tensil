use std::io::{Read, Write};
use std::process::{Command, Stdio};

mod reference {
    pub fn cache(layer: &DeltaState) -> &[f32] {
        &layer.state
    }

    include!("../../src/delta.rs");
}

#[test]
fn emitted_decode_matches_recurrent_cache() {
    let dir = std::env::temp_dir().join(format!("metal-delta-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let source = qwen4_metal_delta::source();
    assert_eq!(source.matches("simd_sum(").count(), 4);
    std::fs::write(
        dir.join("delta.metal"),
        source.replace("#include <metal_stdlib>\nusing namespace metal;", ""),
    )
    .unwrap();
    let exe = dir.join("offline");
    assert!(Command::new("c++")
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-Wno-attributes",
            "tests/offline.cpp",
            "-I"
        ])
        .arg(&dir)
        .arg("-o")
        .arg(&exe)
        .status()
        .unwrap()
        .success());
    let mut child = Command::new(exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let rate: Vec<_> = (1..=32).map(|i| -0.02 * i as f32).collect();
    let bias: Vec<_> = (0..32).map(|i| 0.1 * i as f32 - 1.5).collect();
    let mut layer =
        reference::DeltaState::from_gguf(16, 128, 128, rate.clone(), bias.clone()).unwrap();
    let mut seed = 7u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as i32 as f32 / 1073741824.
    };
    let mut max_error = [0f32; 2];
    for rows in [3usize, 16, 1, 2] {
        let mut qkv: Vec<_> = (0..rows * 8192).map(|_| sample()).collect();
        let mut ba: Vec<_> = (0..rows * 64).map(|_| sample()).collect();
        if rows == 16 {
            qkv[8192..8192 + 128].fill(0.);
            qkv[8192 + 2176..8192 + 2304].fill(1e-5);
            ba[64 + 2] = -100.;
            ba[64 + 35] = 100.;
        }
        let mut out = Vec::new();
        for (qkv, ba) in qkv.chunks_exact(8192).zip(ba.chunks_exact(64)) {
            out.extend(
                layer
                    .forward(
                        &qkv[..2048],
                        &qkv[2048..4096],
                        &qkv[4096..],
                        &ba[32..],
                        &ba[..32],
                    )
                    .unwrap(),
            );
        }
        let mut bytes = vec![0; (out.len() + 524288) * 4];
        let input: Vec<_> = qkv
            .iter()
            .chain(&ba)
            .chain(&rate)
            .chain(&bias)
            .flat_map(|x| x.to_ne_bytes())
            .collect();
        let stdin = child.stdin.as_mut().unwrap();
        stdin.write_all(&(rows as u32).to_ne_bytes()).unwrap();
        stdin.write_all(&input).unwrap();
        child
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(&mut bytes)
            .unwrap();
        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
            let actual = f32::from_ne_bytes(chunk.try_into().unwrap());
            let expected = if i < out.len() {
                out[i]
            } else {
                let j = i - out.len();
                reference::cache(&layer)[j / 16384 * 16384 + j % 128 * 128 + j / 128 % 128]
            };
            let error = (actual - expected).abs();
            assert!(
                error < 2e-6,
                "batch {rows} index {i}: {actual} vs {expected}"
            );
            let max = &mut max_error[usize::from(i >= out.len())];
            *max = max.max(error);
        }
    }
    assert!(child.wait().unwrap().success());
    eprintln!("max absolute error [output, state]: {max_error:?}");
}
