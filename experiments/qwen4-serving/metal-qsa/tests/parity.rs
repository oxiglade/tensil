use std::io::Write;
use std::process::{Command, Stdio};
use tensil::{scaled_dot_product_attention_into, TensorView};

#[path = "../../src/sparse.rs"]
mod sparse;

#[test]
fn emitted_attention() {
    let dir = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .to_owned();
    assert!(Command::new(env!("CARGO_BIN_EXE_metal-qsa"))
        .current_dir(&dir)
        .status()
        .unwrap()
        .success());
    for name in ["qsa_partial", "qsa_int8", "qsa_merge"] {
        let source = std::fs::read_to_string(dir.join(format!("{name}.metal"))).unwrap();
        let body = &source[source.find("[[max_total_threads").unwrap()..];
        std::fs::write(dir.join(format!("{name}.hpp")), body).unwrap();
    }
    let host = dir.join("qsa-host");
    assert!(Command::new("c++")
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-fno-strict-aliasing",
            "-Wno-attributes",
            "tests/host.cpp",
            "-I"
        ])
        .arg(&dir)
        .arg("-o")
        .arg(&host)
        .status()
        .unwrap()
        .success());

    let mut seed = 41u32;
    let mut samples = |n| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648.0
            })
            .collect::<Vec<_>>()
    };
    let fp32 = [0, 1, 63, 64, 65, 131, 2116, 2119];
    let int8 = [1, 2, 65, 131, 256, 257, 258, 2116, 2119];
    let batches = (2..=16)
        .map(|b| (b, b))
        .chain([(66, 3), (264, 16), (2052, 2)]);
    for (len, batch, packed) in fp32
        .into_iter()
        .map(|n| (n, 1, false))
        .chain(int8.map(|n| (n, 1, true)))
        .chain(batches.flat_map(|(n, b)| [(n, b, false), (n, b, true)]))
    {
        let mut selected = Vec::new();
        for r in 0..batch {
            let visible = len + 1 - batch + r;
            let mut scores = samples(visible / 4);
            if visible == 2052 {
                scores[512] = -2.0;
            }
            selected.push(sparse::select_indices(&scores, visible).unwrap());
        }
        let mut qg = samples(batch * 8192);
        let mut k = samples(len * 512);
        let mut v = samples(len * 512);
        if packed && len == 2 {
            v[..64].fill(0.0);
            k[64..128].fill(-0.25);
        }
        if len == 131 {
            let ids = &selected[0];
            qg[..256].fill(1.0);
            k[ids[0] * 512..][..256].fill(10.0);
            k[ids[130] * 512..][..256].fill(11.0);
        }
        let mut child = Command::new(&host)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut input = std::io::BufWriter::new(child.stdin.take().unwrap());
        let history = len - usize::from(packed && batch == 1);
        for x in [batch, history, packed as usize] {
            input.write_all(&(x as u32).to_ne_bytes()).unwrap();
        }
        for (r, ids) in selected.iter().enumerate() {
            input.write_all(&(ids.len() as u32).to_ne_bytes()).unwrap();
            input
                .write_all(&((len + r).saturating_sub(batch) as u32).to_ne_bytes())
                .unwrap();
        }
        for ids in &selected {
            for &id in ids {
                input.write_all(&(id as u32).to_ne_bytes()).unwrap();
            }
            if batch > 1 {
                input
                    .write_all(&vec![0xff; (2051 - ids.len()) * 4])
                    .unwrap();
            }
        }
        let start = if packed { (len - batch) * 512 } else { 0 };
        let exact_k = k[len.saturating_sub(batch) * 512..].to_vec();
        let exact_v = v[len.saturating_sub(batch) * 512..].to_vec();
        for x in qg.iter().chain(&k[start..]).chain(&v[start..]) {
            input.write_all(&x.to_ne_bytes()).unwrap();
        }
        if packed {
            let pages = history.div_ceil(256);
            for page in (0..pages).rev() {
                input
                    .write_all(&(page as u32 * 256 * 272).to_ne_bytes())
                    .unwrap();
            }
            for page in (0..pages).rev() {
                for id in page * 256..(page + 1) * 256 {
                    if id >= history {
                        input.write_all(&[0xff; 1088]).unwrap();
                        continue;
                    }
                    for cache in [&mut k, &mut v] {
                        for block in cache[id * 512..][..512].chunks_exact_mut(64) {
                            let scale = block.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 127.0;
                            input.write_all(&scale.to_ne_bytes()).unwrap();
                            for x in block {
                                let code = if scale == 0.0 {
                                    0
                                } else {
                                    (*x / scale).round() as i8
                                };
                                input.write_all(&code.to_ne_bytes()).unwrap();
                                *x = code as f32 * scale;
                            }
                        }
                    }
                }
            }
        }
        input.flush().unwrap();
        drop(input);
        let result = child.wait_with_output().unwrap();
        assert!(result.status.success());
        assert_eq!(result.stdout.len(), batch * 4096 * 4);

        let mut worst = 0.0f32;
        for (r, ids) in selected.iter().enumerate() {
            let qg = &qg[r * 8192..][..8192];
            let n = ids.len();
            let gather = |cache: &[f32], exact: &[f32]| {
                let mut rows = Vec::new();
                for offset in [0, 256] {
                    for &id in ids {
                        let row = if packed && id == len - batch + r {
                            &exact[r * 512..]
                        } else {
                            &cache[id * 512..]
                        };
                        rows.extend_from_slice(&row[offset..][..256]);
                    }
                }
                rows
            };
            let shape = [1, 2, n, 256];
            let mut expected = vec![0.0; 4096];
            scaled_dot_product_attention_into(
                &TensorView::from_strides(qg, [1, 16, 1, 256], [0, 512, 0, 1], 0).unwrap(),
                &TensorView::from_slice(&gather(&k, &exact_k), shape).unwrap(),
                &TensorView::from_slice(&gather(&v, &exact_v), shape).unwrap(),
                1.0 / 16.0,
                None,
                &mut vec![0.0; n],
                &mut expected,
            )
            .unwrap();
            let output = &result.stdout[r * 16384..][..16384];
            for (i, bytes) in output.chunks_exact(4).enumerate() {
                let gate = qg[i / 256 * 512 + 256 + i % 256];
                let reference = expected[i] * (1.0 / (1.0 + (-gate).exp()));
                let error = (f32::from_ne_bytes(bytes.try_into().unwrap()) - reference).abs();
                assert!(error < 2e-6, "len={len} row={r} index={i} error={error}");
                worst = worst.max(error);
            }
        }
        eprintln!("int8={packed} len={len} batch={batch} max_abs={worst:e}");
    }
}
