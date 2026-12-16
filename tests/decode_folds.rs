#![cfg(all(feature = "metal", target_os = "macos"))]

use std::process::Command;
use tensil::{Device, Dim, Input, Linear, Outputs, Tensor};

// TENSIL_DECODE_FUSE_QKV and the switches the fold needs, the wide4 GEMV, the fused residual and the
// capability route, are read once per process, so each test reruns this binary for its one case:
// once without the fold and once with it. The two runs of one-row decode must write the same Q, K, V
// and projection bits while the route record shows which projections fused. Q never fuses. A
// projection that is also an output keeps its own GEMV, so its value is written.
const CHILD: &str = "TENSIL_DECODE_FOLDS_CHILD";

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 1024. - 2.
}

fn weights(rows: usize, cols: usize, salt: u32, scale: f32) -> Result<Linear, tensil::Error> {
    let bits = (0..rows * cols)
        .map(|i| ((sample(i, salt) * scale).to_bits() >> 16) as u16)
        .collect();
    Linear::dense_bf16([rows, cols], bits)
}

fn counter(route: &str, name: &str) -> usize {
    let at = route.find(&format!("\"{name}\":")).expect(name) + name.len() + 3;
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    route[at..at + digits].parse().unwrap()
}

#[test]
fn fused_qkv_matches_unfused() -> Result<(), tensil::Error> {
    check("fused_qkv_matches_unfused", false)
}

#[test]
fn fused_qkv_writes_requested_projection() -> Result<(), tensil::Error> {
    check("fused_qkv_writes_requested_projection", true)
}

#[test]
fn invalid_decode_switches_reject_stage_runs() {
    if std::env::var_os(CHILD).is_some() {
        assert_eq!(
            run_qkv(false, 1, 1536, 256, 256),
            Err(tensil::Error::Device("Metal stage dispatch failed"))
        );
        return;
    }
    for (switch, value, tile) in [
        ("TENSIL_DECODE_FUSE_QKV", "1", false),
        ("TENSIL_DECODE_FUSE_QKV", "1", true),
        ("TENSIL_METAL_FUSE_RESIDUAL", "1", true),
        ("TENSIL_DECODE_ONE_CB", "0", false),
    ] {
        let out = Command::new(std::env::current_exe().unwrap())
            .args([
                "invalid_decode_switches_reject_stage_runs",
                "--exact",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env_remove("TENSIL_DECODE_GEMV")
            .envs(tile.then_some(("TENSIL_DECODE_GEMV", "tile")))
            .env_remove("TENSIL_METAL_FUSE_RESIDUAL")
            .env_remove("TENSIL_DECODE_FUSE_QKV")
            .env_remove("TENSIL_DECODE_ONE_CB")
            .env(switch, value)
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && log.contains(&format!("invalid {switch}")),
            "{log}"
        );
    }
}

// TENSIL_DECODE_GEMV=wide4 alone opens the decode GEMV on any Apple7 GPU: the forced m1 route, which
// no name gate admits, must fuse the residual like the capability route and write the same bits, each
// within 2^-20 of its sum of magnitudes from a host FP64 product, which x rounded to BF16 would miss.
#[test]
fn wide4_runs_without_capability() -> Result<(), tensil::Error> {
    const NAME: &str = "wide4_runs_without_capability";
    if std::env::var_os(CHILD).is_some() {
        return run_residual();
    }
    let [plain, capability] = ["m1", "m1+capability"].map(|route| {
        let out = Command::new(std::env::current_exe().unwrap())
            .args([NAME, "--exact", "--nocapture", "--test-threads=2"])
            .env(CHILD, "1")
            .env("TENSIL_METAL_ROUTE", route)
            .env("TENSIL_DECODE_GEMV", "wide4")
            .env("TENSIL_METAL_FUSE_RESIDUAL", "1")
            .env_remove("TENSIL_DECODE_FUSE_QKV")
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            out.status.success(),
            "{route}: {stdout}{}",
            String::from_utf8_lossy(&out.stderr)
        );
        stdout
            .lines()
            .find_map(|l| l.strip_prefix("bits "))
            .expect(route)
            .to_owned()
    });
    assert_eq!(plain, capability);
    assert_eq!(plain.len(), 1536 * 8);
    let w: Vec<f64> = (0..1536 * 1536)
        .map(|i| f64::from(f32::from_bits(((sample(i, 7) / 16.).to_bits() >> 16) << 16)))
        .collect();
    let x: Vec<f64> = (0..1536).map(|i| f64::from(sample(i, 8))).collect();
    for (c, h) in plain.as_bytes().chunks(8).enumerate() {
        let got = f32::from_bits(u32::from_str_radix(std::str::from_utf8(h).unwrap(), 16).unwrap());
        let (mut want, mut size) = (x[c], x[c].abs());
        for (k, &xk) in x.iter().enumerate() {
            want += xk * w[c * 1536 + k];
            size += (xk * w[c * 1536 + k]).abs();
        }
        assert!(
            (f64::from(got) - want).abs() <= size * 2f64.powi(-20),
            "column {c}: {got:e} vs {want:e}, size {size:e}"
        );
    }
    Ok(())
}

fn run_residual() -> Result<(), tensil::Error> {
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let x = Input::new((Dim::dynamic(1..=8)?, 1536))?;
    let xt = Tensor::input(&x);
    let mut outputs = Outputs::new();
    let y = outputs.request(&(&xt.project(&weights(1536, 1536, 7, 1. / 16.)?)? + &xt)?);
    let plan = outputs.prepare(&mut ws)?;
    let mut xb = x.reserve(device)?;
    xb.fill([1, 1536], |i| sample(i, 8))?;
    let mut yb = y.reserve(device)?;
    device.bf16_route(true);
    plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
    let route = device.bf16_route(true).unwrap();
    assert_eq!(counter(&route, "residual_gemv_dispatches"), 1, "{route}");
    let bits: String = yb
        .read()?
        .iter()
        .map(|v| format!("{:08x}", v.to_bits()))
        .collect();
    println!("bits {bits}");
    Ok(())
}

fn check(name: &str, request_projection: bool) -> Result<(), tensil::Error> {
    if std::env::var_os(CHILD).is_some() {
        if !request_projection {
            run_qkv(false, 2, 1536, 256, 256)?;
            run_qkv(false, 1, 1024, 256, 256)?;
            run_qkv(false, 1, 1536, 256, 128)?;
            run_qkv(false, 1, 1536, 1536, 256)?;
        }
        return run_qkv(request_projection, 1, 1536, 256, 256);
    }
    let route = std::env::var("TENSIL_METAL_ROUTE").unwrap_or_default();
    let route = match route.as_str() {
        "" => "m1+capability".to_owned(),
        r if r.split('+').any(|p| p == "capability") => route,
        r => format!("{r}+capability"),
    };
    let [off, on] = [false, true].map(|fused| {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args([name, "--exact", "--nocapture", "--test-threads=2"])
            .env(CHILD, "1")
            .env("TENSIL_METAL_ROUTE", &route)
            .env("TENSIL_DECODE_GEMV", "wide4")
            .env("TENSIL_METAL_FUSE_RESIDUAL", "1")
            .env_remove("TENSIL_DECODE_FUSE_QKV");
        if fused {
            child.env("TENSIL_DECODE_FUSE_QKV", "1");
        }
        let out = child.output().unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            out.status.success(),
            "fused {fused}: {stdout}{}",
            String::from_utf8_lossy(&out.stderr)
        );
        stdout
            .lines()
            .filter_map(|l| l.strip_prefix("bits "))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    });
    assert_eq!(off.len(), if request_projection { 4 } else { 20 });
    assert_eq!(off, on);
    Ok(())
}

fn run_qkv(
    request_projection: bool,
    n: usize,
    inputs: usize,
    k_width: usize,
    v_width: usize,
) -> Result<(), tensil::Error> {
    let fused = std::env::var_os("TENSIL_DECODE_FUSE_QKV").is_some();
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let rows = Dim::dynamic(1..=8)?;
    let keys = Dim::dynamic(1..=8)?;
    let (x, rot) = (
        Input::new((rows, inputs))?,
        Input::new((rows, 1, 64, 2, 2))?,
    );
    let xt = Tensor::input(&x);
    let rotation = Tensor::input(&rot);
    let project = |salt, width| -> Result<(Tensor<2>, Tensor<2>), tensil::Error> {
        let bias = (0..width).map(|i| sample(i, salt ^ 0x55)).collect();
        let p = xt.project(&weights(width, inputs, salt, 1. / 16.)?)?;
        let sum = (&p + &Tensor::constant_owned([width], bias)?)?;
        Ok((p, sum))
    };
    let rope = |sum: Tensor<2>, heads| -> Result<Tensor<2>, tensil::Error> {
        let pairs = sum
            .reshape((rows, heads, 2, 64, 1))?
            .permute([0, 1, 3, 2, 4])?;
        rotation
            .matmul(&pairs)?
            .permute([0, 1, 3, 2, 4])?
            .reshape((rows, heads * 128))
    };
    let (kp, ks) = project(1, k_width)?;
    let mut outputs = Outputs::new();
    let q = outputs.request(&rope(project(6, 1536)?.1, 12)?);
    let (_, k) = rope(ks, k_width / 128)?.append_rows(keys, &mut outputs)?;
    let (_, v) = project(2, v_width)?.1.append_rows(keys, &mut outputs)?;
    let projection = request_projection.then(|| outputs.request(&kp));
    let plan = outputs.prepare(&mut ws)?;

    let (mut xb, mut rb) = (x.reserve(device)?, rot.reserve(device)?);
    xb.fill([n, inputs], |i| sample(i, 3))?;
    rb.fill([n, 1, 64, 2, 2], |i| {
        let angle = (i / 4) as f32 * 0.37;
        let (s, c) = angle.sin_cos();
        [c, -s, s, c][i % 4]
    })?;
    let (mut qb, mut kb, mut vb) = (q.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
    kb.fill([3, k_width], |i| sample(i, 4))?;
    vb.fill([3, v_width], |i| sample(i, 5))?;
    let bits = |b: &[f32]| {
        b.iter()
            .map(|v| format!("{:08x}", v.to_bits()))
            .collect::<String>()
    };
    device.bf16_route(true);
    let raw = match &projection {
        Some(p) => {
            let mut pb = p.reserve(device)?;
            pb.fill([1, k_width], |_| f32::NAN)?;
            plan.run(
                &mut ws,
                (x.bind(&xb), rot.bind(&rb)),
                [
                    q.bind(&mut qb),
                    k.bind(&mut kb),
                    v.bind(&mut vb),
                    p.bind(&mut pb),
                ],
            )?;
            let read = pb.read()?;
            assert!(read.iter().all(|v| !v.is_nan()), "projection");
            bits(read)
        }
        None => {
            plan.run(
                &mut ws,
                (x.bind(&xb), rot.bind(&rb)),
                [q.bind(&mut qb), k.bind(&mut kb), v.bind(&mut vb)],
            )?;
            String::new()
        }
    };
    let route = device.bf16_route(true).unwrap();
    let eligible = fused && n == 1 && inputs == 1536;
    let folded =
        usize::from(eligible && !request_projection) + usize::from(eligible && v_width == 256);
    let posts = if n == 1 {
        2 + usize::from(v_width == 256)
    } else {
        0
    };
    let expected = [folded, posts - folded];
    let ran = ["fused_qkv_dispatches", "post_qkv_dispatches"].map(|n| counter(&route, n));
    assert_eq!(ran, expected, "fused {fused}: {route}");
    let key = kb.read()?;
    assert_eq!(key.len(), (3 + n) * k_width);
    println!("bits Q {}", bits(qb.read()?));
    println!("bits K {}", bits(key));
    println!("bits V {}", bits(vb.read()?));
    println!("bits projection {raw}");
    Ok(())
}
