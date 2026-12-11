#![cfg(all(feature = "metal", feature = "cubecl", target_os = "macos"))]

use std::process::Command;
use tensil::{Device, Dim, Input, Linear, Outputs, Tensor};

// TENSIL_FP32_GEMM is read when a plan prepares, so each test reruns this binary with the switch for
// its one case. Rows 40 and 104 take the split and the full tiles, both with a row tail. A projection
// must stay within 2^-17 of its sum of absolute products from a host FP64 product of the unrounded
// FP32 inputs, which x rounded to BF16 would miss. An MLP whose down projection adds its input checks
// the fused gate/up SwiGLU against the same host product, and its residual epilogue. The fused product of a
// subnormal SiLU must match the unfused graph's. A Q/K/V triple runs as one multi GEMM and an O projection
// adds its residual in the epilogue; 8 rows take neither. With TENSIL_FP32_SPLITK=1 the 40-row O and down
// projections split K and must meet the same bounds.
const CHILD: &str = "TENSIL_FP32_GEMM_CHILD";

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 1024. - 2. + ((x >> 8) & 4095) as f32 / 4194304.
}

fn counter(route: &str, name: &str) -> usize {
    let at = route.find(&format!("\"{name}\":")).expect(name) + name.len() + 3;
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    route[at..at + digits].parse().unwrap()
}

fn bf16_weights(rows: usize, cols: usize, salt: u32) -> (Vec<u16>, Vec<f64>) {
    let bits: Vec<u16> = (0..rows * cols)
        .map(|i| ((sample(i, salt) / 64.).to_bits() >> 16) as u16)
        .collect();
    let w = bits
        .iter()
        .map(|&b| f64::from(f32::from_bits(u32::from(b) << 16)))
        .collect();
    (bits, w)
}

fn child(name: &str) {
    child_with(name, false)
}

fn child_with(name: &str, splitk: bool) {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    if splitk {
        cmd.env("TENSIL_FP32_SPLITK", "1");
    }
    let out = cmd
        .args([name, "--exact", "--nocapture", "--test-threads=2"])
        .env(CHILD, "1")
        .env("TENSIL_FP32_GEMM", "mma")
        .env("TENSIL_METAL_FUSE_RESIDUAL", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn fp32_x_gemm_matches_fp64() -> Result<(), tensil::Error> {
    if std::env::var_os(CHILD).is_some() {
        return projection();
    }
    child("fp32_x_gemm_matches_fp64");
    Ok(())
}

#[test]
fn fp32_x_mlp_matches_fp64() -> Result<(), tensil::Error> {
    if std::env::var_os(CHILD).is_some() {
        return mlp();
    }
    child("fp32_x_mlp_matches_fp64");
    Ok(())
}

#[test]
fn fp32_x_swiglu_keeps_subnormals() -> Result<(), tensil::Error> {
    if std::env::var_os(CHILD).is_some() {
        return subnormal_swiglu();
    }
    child("fp32_x_swiglu_keeps_subnormals");
    Ok(())
}

#[test]
fn fp32_x_qkv_and_residual_match_fp64() -> Result<(), tensil::Error> {
    if std::env::var_os(CHILD).is_some() {
        return attention_projections();
    }
    child("fp32_x_qkv_and_residual_match_fp64");
    Ok(())
}

#[test]
fn fp32_x_splitk_residual_matches_fp64() -> Result<(), tensil::Error> {
    if std::env::var_os(CHILD).is_some() {
        attention_projections()?;
        return mlp();
    }
    child_with("fp32_x_splitk_residual_matches_fp64", true);
    Ok(())
}

// Split-K's planes come out of the plan's scratch budget: at the smallest budget that prepares, no room
// is left for them, so the 40-row residual projection runs unsplit; unlimited, it splits. Both stay
// within the bound of the host FP64 product.
#[test]
fn fp32_x_splitk_fits_the_scratch_budget() -> Result<(), tensil::Error> {
    if std::env::var_os(CHILD).is_none() {
        child_with("fp32_x_splitk_fits_the_scratch_budget", true);
        return Ok(());
    }
    let (k, rows) = (1536, 40);
    let (bits, w) = bf16_weights(k, k, 12);
    let device = Device::Metal;
    let x = Input::new((Dim::dynamic(1..=512)?, k))?;
    let xs: Vec<f32> = (0..rows * k).map(|i| sample(i, 13)).collect();
    let mut xb = x.reserve(device)?;
    xb.fill([rows, k], |i| xs[i])?;
    let prepare = |mut outputs: Outputs| {
        let xt = Tensor::input(&x);
        let y = outputs.request(&(&xt.project(&Linear::dense_bf16([k, k], bits.clone())?)? + &xt)?);
        let mut ws = device.workspace()?;
        outputs.prepare(&mut ws).map(|plan| (y, plan, ws))
    };
    let tight = [0, 512 * k * 4]
        .into_iter()
        .find(|&limit| prepare(Outputs::new().with_scratch_limit(limit)).is_ok())
        .expect("a budget that fits the scratch");
    for (outputs, splits) in [
        (Outputs::new().with_scratch_limit(tight), 0),
        (Outputs::new(), 1),
    ] {
        let (y, plan, mut ws) = prepare(outputs)?;
        let mut yb = y.reserve(device)?;
        device.bf16_route(true);
        plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
        let route = device.bf16_route(true).unwrap();
        assert_eq!(counter(&route, "fp32_splitk_dispatches"), splits, "{route}");
        check("O", &yb.read()?.to_vec(), &xs, &w, Some(&xs), k, k);
    }
    Ok(())
}

// Graphs whose FP32 GEMMs cannot run, or a budget too tight for their non-aliased slots, still prepare
// within the scratch the plan took without TENSIL_FP32_GEMM, and a tight 512-row MLP runs and agrees with
// the unlimited plan. The 8-row budgets are three 8960-wide slots and two 64-wide ones; the 512-row one is
// three 8960-wide slots, against 1536 more columns when the product keeps off x.
#[test]
fn fp32_x_plans_fit_their_old_budgets() -> Result<(), tensil::Error> {
    if std::env::var_os(CHILD).is_none() {
        child("fp32_x_plans_fit_their_old_budgets");
        return Ok(());
    }
    // The one-row residual fusion keeps x apart from the sum on its own; the budgets are without it.
    std::env::remove_var("TENSIL_METAL_FUSE_RESIDUAL");
    let device = Device::Metal;
    let x = |rows: usize, k: usize| Input::new((Dim::dynamic(1..=rows)?, k));
    let rows = Dim::dynamic(1..=8)?;
    let (a, r) = (Input::new((rows, 64))?, Input::new((rows, 64))?);
    let at = (&Tensor::input(&a) + &Tensor::input(&a))?;
    let (bits, _) = bf16_weights(64, 64, 7);
    let s = (&at.project(&Linear::dense_bf16([64, 64], bits)?)? + &Tensor::input(&r))?;
    let mut outputs = Outputs::new();
    let _y = outputs.request(&s.silu());
    outputs
        .with_scratch_limit(2 * 8 * 64 * 4)
        .prepare(&mut device.workspace()?)?;
    let (k, n) = (1536, 8960);
    let [(gb, _), (ub, _)] = [(n, k, 3), (n, k, 4)].map(|(r, c, s)| bf16_weights(r, c, s));
    let mlp = |rows: usize, mut outputs: Outputs| -> Result<_, tensil::Error> {
        let a = x(rows, k)?;
        let at = (&Tensor::input(&a) + &Tensor::input(&a))?;
        let gate = at.project(&Linear::dense_bf16([n, k], gb.clone())?)?;
        let up = at.project(&Linear::dense_bf16([n, k], ub.clone())?)?;
        let y = outputs.request(&(&gate.silu() * &up)?.silu());
        let mut ws = device.workspace()?;
        let plan = outputs.prepare(&mut ws)?;
        Ok((a, y, plan, ws))
    };
    mlp(8, Outputs::new().with_scratch_limit(3 * 8 * n * 4))?;
    let mut runs = Vec::new();
    for outputs in [
        Outputs::new(),
        Outputs::new().with_scratch_limit(3 * 512 * n * 4),
    ] {
        let (a, y, plan, mut ws) = mlp(512, outputs)?;
        let (mut ab, mut yb) = (a.reserve(device)?, y.reserve(device)?);
        ab.fill([512, k], |i| sample(i, 6))?;
        plan.run(&mut ws, [a.bind(&ab)], [y.bind(&mut yb)])?;
        runs.push(yb.read()?.to_vec());
    }
    // The tight plan has no room for the gate/up GEMM, so it projects unfused and sums in another order.
    let at = runs[0]
        .iter()
        .zip(&runs[1])
        .position(|(a, b)| !((a - b).abs() <= 1e-3 * (1. + a.abs())));
    assert_eq!(at, None, "tight 512-row MLP");
    Ok(())
}

fn splitk(rows: usize) -> usize {
    usize::from(std::env::var_os("TENSIL_FP32_SPLITK").is_some() && (32..=64).contains(&rows))
}

fn check(what: &str, got: &[f32], x: &[f32], w: &[f64], add: Option<&[f32]>, k: usize, n: usize) {
    for r in 0..got.len() / n {
        for c in 0..n {
            let base = add.map_or(0., |a| f64::from(a[r * n + c]));
            let (mut sum, mut scale) = (base, base.abs());
            for i in 0..k {
                let p = f64::from(x[r * k + i]) * w[c * k + i];
                sum += p;
                scale += p.abs();
            }
            let v = f64::from(got[r * n + c]);
            assert!(
                (v - sum).abs() <= scale * 2f64.powi(-17),
                "{what}, row {r}, column {c}: {v:e} vs {sum:e}, scale {scale:e}"
            );
        }
    }
}

fn attention_projections() -> Result<(), tensil::Error> {
    let (k, kv) = (1536, 256);
    let [(qb, qw), (kb, kw), (vb, vw), (ob, ow)] =
        [(k, 7), (kv, 8), (kv, 9), (k, 10)].map(|(n, s)| bf16_weights(n, k, s));
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let x = Input::new((Dim::dynamic(1..=512)?, k))?;
    let xt = Tensor::input(&x);
    let q = xt.project(&Linear::dense_bf16([k, k], qb)?)?;
    let kt = xt.project(&Linear::dense_bf16([kv, k], kb)?)?;
    let vt = xt.project(&Linear::dense_bf16([kv, k], vb)?)?;
    let o = (&q.project(&Linear::dense_bf16([k, k], ob)?)? + &xt)?;
    let mut outputs = Outputs::new();
    let [qo, ko, vo, oo] = [&q, &kt, &vt, &o].map(|t| outputs.request(t));
    let plan = outputs.prepare(&mut ws)?;
    let mut xb = x.reserve(device)?;
    let (mut qy, mut ky) = (qo.reserve(device)?, ko.reserve(device)?);
    let (mut vy, mut oy) = (vo.reserve(device)?, oo.reserve(device)?);
    for rows in [8, 40, 104] {
        let xs: Vec<f32> = (0..rows * k).map(|i| sample(i, 11)).collect();
        xb.fill([rows, k], |i| xs[i])?;
        device.bf16_route(true);
        plan.run(
            &mut ws,
            [x.bind(&xb)],
            [
                qo.bind(&mut qy),
                ko.bind(&mut ky),
                vo.bind(&mut vy),
                oo.bind(&mut oy),
            ],
        )?;
        let route = device.bf16_route(true).unwrap();
        let fused = usize::from(rows >= 32);
        let ran = [
            "joined_projection_dispatches",
            "residual_projection_dispatches",
        ]
        .map(|n| counter(&route, n));
        assert_eq!(ran, [fused, fused], "rows {rows}: {route}");
        assert_eq!(
            counter(&route, "fp32_splitk_dispatches"),
            splitk(rows),
            "rows {rows}: {route}"
        );
        let qs = qy.read()?.to_vec();
        check(&format!("q, rows {rows}"), &qs, &xs, &qw, None, k, k);
        check(
            &format!("k, rows {rows}"),
            ky.read()?,
            &xs,
            &kw,
            None,
            k,
            kv,
        );
        check(
            &format!("v, rows {rows}"),
            vy.read()?,
            &xs,
            &vw,
            None,
            k,
            kv,
        );
        check(
            &format!("o, rows {rows}"),
            oy.read()?,
            &qs,
            &ow,
            Some(&xs),
            k,
            k,
        );
    }
    Ok(())
}

fn projection() -> Result<(), tensil::Error> {
    let (k, n) = (1536, 8960);
    let (bits, w) = bf16_weights(n, k, 1);
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let x = Input::new((Dim::dynamic(1..=512)?, k))?;
    let mut outputs = Outputs::new();
    let y = outputs.request(&Tensor::input(&x).project(&Linear::dense_bf16([n, k], bits)?)?);
    let plan = outputs.prepare(&mut ws)?;
    let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
    for rows in [40, 104] {
        let xs: Vec<f32> = (0..rows * k).map(|i| sample(i, 2)).collect();
        xb.fill([rows, k], |i| xs[i])?;
        device.bf16_route(true);
        plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
        let out = yb.read()?.to_vec();
        let route = device.bf16_route(true).unwrap();
        assert_eq!(counter(&route, "bf16_gemm"), 1, "rows {rows}: {route}");
        for r in 0..rows {
            for c in 0..n {
                let (mut sum, mut scale) = (0f64, 0f64);
                for i in 0..k {
                    let p = f64::from(xs[r * k + i]) * w[c * k + i];
                    sum += p;
                    scale += p.abs();
                }
                let got = f64::from(out[r * n + c]);
                assert!(
                    (got - sum).abs() <= scale * 2f64.powi(-17),
                    "rows {rows}, row {r}, column {c}: {got:e} vs {sum:e}, scale {scale:e}"
                );
            }
        }
    }
    Ok(())
}

fn mlp() -> Result<(), tensil::Error> {
    let (k, n) = (1536, 8960);
    let [(gb, gw), (ub, uw), (db, dw)] =
        [(n, k, 3), (n, k, 4), (k, n, 5)].map(|(r, c, s)| bf16_weights(r, c, s));
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let x = Input::new((Dim::dynamic(1..=512)?, k))?;
    let xt = Tensor::input(&x);
    let gate = xt.project(&Linear::dense_bf16([n, k], gb)?)?;
    let up = xt.project(&Linear::dense_bf16([n, k], ub)?)?;
    let swiglu = (&gate.silu() * &up)?;
    let down = swiglu.project(&Linear::dense_bf16([k, n], db)?)?;
    let mut outputs = Outputs::new();
    let y = outputs.request(&(&down + &xt)?);
    let hy = outputs.request(&swiglu);
    let plan = outputs.prepare(&mut ws)?;
    let (mut xb, mut yb, mut hb) = (x.reserve(device)?, y.reserve(device)?, hy.reserve(device)?);
    for rows in [40, 104] {
        let xs: Vec<f32> = (0..rows * k).map(|i| sample(i, 6)).collect();
        xb.fill([rows, k], |i| xs[i])?;
        device.bf16_route(true);
        plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb), hy.bind(&mut hb)])?;
        let out = yb.read()?.to_vec();
        let hs = hb.read()?.to_vec();
        let route = device.bf16_route(true).unwrap();
        let ran = ["bf16_swiglu", "bf16_gemm", "residual_projection_dispatches"]
            .map(|n| counter(&route, n));
        assert_eq!(ran, [1, 1, 1], "rows {rows}: {route}");
        assert_eq!(
            counter(&route, "fp32_splitk_dispatches"),
            splitk(rows),
            "rows {rows}: {route}"
        );
        for r in 0..rows {
            let xr = &xs[r * k..][..k];
            let h: Vec<f64> = (0..n)
                .map(|c| {
                    let dot = |w: &[f64]| {
                        xr.iter()
                            .zip(&w[c * k..][..k])
                            .fold((0., 0.), |(s, a), (&x, w)| {
                                let p = f64::from(x) * w;
                                (s + p, a + p.abs())
                            })
                    };
                    let ((g, gs), (u, us)) = (dot(&gw), dot(&uw));
                    let h = g / (1. + (-g).exp()) * u;
                    // x rounded to BF16 misses this by up to 16 times.
                    let got = f64::from(hs[r * n + c]);
                    assert!(
                        (got - h).abs() <= (gs * u.abs() + g.abs() * us) * 2f64.powi(-17),
                        "rows {rows}, row {r}, SwiGLU column {c}: {got:e} vs {h:e}"
                    );
                    h
                })
                .collect();
            for c in 0..k {
                let (mut sum, mut scale) = (f64::from(xr[c]), f64::from(xr[c]).abs());
                for (i, &hi) in h.iter().enumerate() {
                    let p = hi * dw[c * n + i];
                    sum += p;
                    scale += p.abs();
                }
                let got = f64::from(out[r * k + c]);
                assert!(
                    (got - sum).abs() <= scale * 2f64.powi(-12),
                    "rows {rows}, row {r}, column {c}: {got:e} vs {sum:e}, scale {scale:e}"
                );
            }
        }
    }
    Ok(())
}

// x = [1, 0, ...] makes every gate -93 and every up 2^127 exactly, so SiLU(gate) is subnormal and the
// product is about -0.6455 where the multiply keeps it, -0 where it flushes. Requesting gate as well keeps
// the unfused graph off the fused SwiGLU.
fn subnormal_swiglu() -> Result<(), tensil::Error> {
    let (k, n) = (1536, 8960);
    let first = |bits: u16| -> Vec<u16> {
        (0..n * k)
            .map(|i| if i % k == 0 { bits } else { 0 })
            .collect()
    };
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let x = Input::new((Dim::dynamic(1..=512)?, k))?;
    let xt = Tensor::input(&x);
    let gate = xt.project(&Linear::dense_bf16([n, k], first(0xc2ba))?)?;
    let up = xt.project(&Linear::dense_bf16([n, k], first(0x7f00))?)?;
    let h = (&gate.silu() * &up)?;
    let (mut fused, mut unfused) = (Outputs::new(), Outputs::new());
    let (hf, hu, g) = (
        fused.request(&h),
        unfused.request(&h),
        unfused.request(&gate),
    );
    let (fused, unfused) = (fused.prepare(&mut ws)?, unfused.prepare(&mut ws)?);
    let (mut xb, mut hfb, mut hub, mut gb) = (
        x.reserve(device)?,
        hf.reserve(device)?,
        hu.reserve(device)?,
        g.reserve(device)?,
    );
    let want = -93. / (1. + 93f64.exp()) * 2f64.powi(127);
    for rows in [40, 104] {
        xb.fill([rows, k], |i| if i % k == 0 { 1. } else { 0. })?;
        device.bf16_route(true);
        fused.run(&mut ws, [x.bind(&xb)], [hf.bind(&mut hfb)])?;
        let route = device.bf16_route(true).unwrap();
        assert_eq!(counter(&route, "bf16_swiglu"), 1, "rows {rows}: {route}");
        unfused.run(&mut ws, [x.bind(&xb)], [hu.bind(&mut hub), g.bind(&mut gb)])?;
        let route = device.bf16_route(true).unwrap();
        assert_eq!(counter(&route, "bf16_swiglu"), 0, "rows {rows}: {route}");
        let (have, base) = (hfb.read()?.to_vec(), hub.read()?.to_vec());
        for i in 0..rows * n {
            assert_eq!(
                have[i].to_bits(),
                base[i].to_bits(),
                "rows {rows}, element {i}"
            );
            assert!(
                (f64::from(have[i]) - want).abs() <= want.abs() * 2f64.powi(-16),
                "rows {rows}, element {i}: {} vs {want:e}",
                have[i]
            );
        }
    }
    Ok(())
}
