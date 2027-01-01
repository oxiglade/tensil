#[path = "../../src/sparse.rs"]
mod sparse;

use qwen4_metal_select::{index_scores_source, sparse_rows_source};
use std::io::{Read, Write};
use std::process::{Command, Stdio};

#[test]
fn emitted_rows_match_reference() {
    let source = sparse_rows_source();
    let scoring = index_scores_source();
    assert!(scoring.contains("#pragma STDC FP_CONTRACT OFF"));
    let dir = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .to_owned();
    // Keep the emitted body, sharing its threadgroup storage across host threads.
    let kernel = source
        .split_once("[[kernel]] ")
        .unwrap()
        .1
        .replace("alignas(4) threadgroup char", "alignas(4) static char");
    let scorer = scoring.split_once("[[kernel]] ").unwrap().1;
    std::fs::write(dir.join("kernel.hpp"), format!("{scorer}\n{kernel}")).unwrap();
    let exe = dir.join("select-host");
    assert!(Command::new("c++")
        .args([
            "-std=c++20",
            "-pthread",
            "-O2",
            "-ffp-contract=off",
            "-fno-strict-aliasing",
            "-Wno-attributes",
            "tests/host.cpp",
            "-I"
        ])
        .arg(dir)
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
    let mut input = child.stdin.take().unwrap();
    let mut output = child.stdout.take().unwrap();
    let mut run = |len: usize, batch: usize, query: &[f32], data: Vec<f32>| {
        let heads = query.len() / (128 * batch);
        assert_eq!(
            data.len(),
            (len + batch - 1) / 4 * if heads == 0 { 1 } else { 128 }
        );
        input.write_all(&(len as u32).to_ne_bytes()).unwrap();
        input.write_all(&(heads as u32).to_ne_bytes()).unwrap();
        input.write_all(&(batch as u32).to_ne_bytes()).unwrap();
        for chunk in query.chunks(4096).chain(data.chunks(4096)) {
            input
                .write_all(
                    &chunk
                        .iter()
                        .flat_map(|x| x.to_ne_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
        }
        let mut references = Vec::new();
        for b in 0..batch {
            let len = len + b;
            if heads == 0 {
                references.push(sparse::select_indices(&data, len));
                continue;
            }
            let query = &query[b * heads * 128..(b + 1) * heads * 128];
            let mut actual = vec![0; len / 4 * 4];
            output.read_exact(&mut actual).unwrap();
            let scores: Vec<_> = data
                .chunks_exact(128)
                .take(len / 4)
                .enumerate()
                .map(|(i, pool)| {
                    let mut score = 0.0f32;
                    for head in query.chunks_exact(128) {
                        let dot: f32 = head.iter().zip(pool).map(|(q, k)| q * k).sum();
                        score += dot.max(0.0) / 128f32.sqrt();
                    }
                    assert_eq!(
                        score.to_ne_bytes(),
                        actual[i * 4..i * 4 + 4],
                        "len={len}, group={i}"
                    );
                    score
                })
                .collect();
            references.push(sparse::select_indices(&scores, len));
        }
        for (b, reference) in references.into_iter().enumerate() {
            let len = len + b;
            let mut bytes = [0; 2052 * 4];
            output.read_exact(&mut bytes).unwrap();
            let mut words = bytes
                .chunks_exact(4)
                .map(|b| u32::from_ne_bytes(b.try_into().unwrap()));
            let count = words.next().unwrap();
            match reference {
                Ok(expected) => {
                    assert_eq!(count as usize, expected.len(), "len={len}");
                    for (i, row) in words.enumerate() {
                        assert_eq!(
                            row,
                            expected.get(i).map_or(u32::MAX, |&x| x as u32),
                            "len={len}, row={i}"
                        );
                    }
                }
                Err(_) => assert_eq!(count, u32::MAX),
            }
        }
    };
    let mut check = |len, scores| run(len, 1, &[], scores);
    for len in (0..4).chain(2047..=2055) {
        let mut scores = vec![1.; len / 4];
        if scores.len() > 512 {
            scores[17] = 0.;
            scores[512] = 2.;
        }
        check(len, scores);
    }
    for n in [32768, 65536] {
        check(n * 4, vec![1.; n]);
        check(n * 4 - 1, vec![f32::NEG_INFINITY; n - 1]);
        check(
            n * 4 + 2,
            (0..n)
                .map(|i| if i % 173 == 0 { -1. } else { f32::NEG_INFINITY })
                .collect(),
        );
        check(
            n * 4 + 3,
            (0..n)
                .map(|i| match i % 401 {
                    0 => f32::INFINITY,
                    1 => f32::from_bits(1),
                    2 => -f32::from_bits(1),
                    3 => f32::NEG_INFINITY,
                    _ if i % 2 == 0 => -0.,
                    _ => 0.,
                })
                .collect(),
        );
        check(
            n * 4 - 2,
            (0..n - 1)
                .map(|i| ((i * 7919) % 4093) as f32 - 2000.)
                .collect(),
        );
    }
    check(2052, vec![f32::NAN; 513]);

    let mut query = vec![0.; 3 * 128];
    query[..2].copy_from_slice(&[1., -(1. + f32::EPSILON)]);
    query[128..131].copy_from_slice(&[1., 1., 1.]);
    query[383] = -1.;
    let mut keys = vec![0.; 513 * 128];
    keys[..2].copy_from_slice(&[1., 1. - f32::EPSILON]);
    keys[2] = -3.;
    keys[128..131].copy_from_slice(&[16777216., 1., -16777216.]);
    keys[255] = -0.5;
    keys[513 * 128 - 1] = -1.;
    run(2051, 2, &query.repeat(2), keys);
    run(131075, 1, &query, vec![1.; 32768 * 128]);

    let mut state = 17u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state as i32 as f32) / 1073741824.
    };
    let query: Vec<_> = (0..8 * 128).map(|_| sample()).collect();
    run(
        262146,
        1,
        &query,
        (0..65536 * 128).map(|_| sample()).collect(),
    );
    for (len, batch) in (3..16)
        .map(|b| (254, b))
        .chain([(1, 16), (2045, 16), (262132, 16)])
    {
        let query: Vec<_> = (0..batch * 128).map(|_| sample()).collect();
        let keys = (0..(len + batch - 1) / 4 * 128).map(|_| sample()).collect();
        run(len, batch, &query, keys);
    }
    drop(input);
    assert!(child.wait().unwrap().success());
}
