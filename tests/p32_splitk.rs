#![cfg(all(feature = "metal", feature = "cubecl", target_os = "macos"))]

use tensil::{Device, Dim, Input, Linear, Outputs, PreparedRows, RowOutput, Tensor, Workspace};

// TENSIL_P32_SPLITK is read when a plan prepares, so this binary holds only this test and prepares
// one plan without it and one each with N=4 and N=7; 7 leaves a remainder of K steps. Each plan has a 1536-to-256 projection plus a bias, a
// 1536-to-1536 projection plus its input and a residual plus an 8960-to-1536 projection, the shapes of
// Qwen2.5-1.5B's K, O and down. At exactly 32 rows the split runs all three and their adds in its
// reduce. Each result stays within 2^-17 of its sum of absolute products from a host FP64 product, and
// within twice that of the unsplit result, and two split runs agree bit for bit. At 31 and 33 rows
// nothing splits, so both plans agree bit for bit. The receipt names p32_splitk only under the switch,
// and a value outside 2 to 16 fails preparation. The kernels are generated, so this needs `cubecl`. A
// route that forces Apple7 families keeps project_tile on GPUs that report none.
const ROWS: usize = 64;

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 1024. - 2. + ((x >> 8) & 4095) as f32 / 4194304.
}

fn counter(route: &str, name: &str) -> Option<usize> {
    let at = route.find(&format!("\"{name}\":"))? + name.len() + 3;
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    Some(route[at..at + digits].parse().unwrap())
}

fn bf16(rows: usize, cols: usize, salt: u32) -> (Vec<u16>, Vec<f64>) {
    let bits: Vec<u16> = (0..rows * cols)
        .map(|i| ((sample(i, salt) / 64.).to_bits() >> 16) as u16)
        .collect();
    let w = bits
        .iter()
        .map(|&b| f64::from(f32::from_bits(u32::from(b) << 16)))
        .collect();
    (bits, w)
}

struct Net {
    x: Input<2>,
    h: Input<2>,
    r: Input<2>,
}

type Prepared = (PreparedRows, Workspace, [RowOutput<2>; 3]);

fn prepare(
    net: &Net,
    weights: &[(Vec<u16>, Vec<f64>); 3],
    bias: &[f32],
) -> Result<Prepared, tensil::Error> {
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let (x, h, r) = (
        Tensor::input(&net.x),
        Tensor::input(&net.h),
        Tensor::input(&net.r),
    );
    let k = (&x.project(&Linear::dense_bf16([256, 1536], weights[0].0.clone())?)?
        + &Tensor::constant_owned([256], bias.to_vec())?)?;
    let o = (&x.project(&Linear::dense_bf16([1536, 1536], weights[1].0.clone())?)? + &x)?;
    let d = (&r + &h.project(&Linear::dense_bf16([1536, 8960], weights[2].0.clone())?)?)?;
    let mut outputs = Outputs::new();
    let outs = [k, o, d].map(|t| outputs.request(&t));
    Ok((outputs.prepare(&mut ws)?, ws, outs))
}

#[test]
fn p32_splitk_matches_unsplit_and_fp64() -> Result<(), tensil::Error> {
    if std::env::var_os("TENSIL_METAL_ROUTE").is_none() {
        std::env::set_var("TENSIL_METAL_ROUTE", "m1");
    }
    std::env::remove_var("TENSIL_P32_SPLITK");
    let device = Device::Metal;
    let rows = Dim::dynamic(1..=ROWS)?;
    let net = Net {
        x: Input::new((rows, 1536))?,
        h: Input::new((rows, 8960))?,
        r: Input::new((rows, 1536))?,
    };
    let weights = [bf16(256, 1536, 1), bf16(1536, 1536, 2), bf16(1536, 8960, 3)];
    let bias: Vec<f32> = (0..256).map(|i| sample(i, 4)).collect();

    let (stock, mut stock_ws, stock_outs) = prepare(&net, &weights, &bias)?;
    assert!(!device.bf16_route(true).unwrap().contains("\"p32_splitk"));
    for bad in ["1", "17", "four", ""] {
        std::env::set_var("TENSIL_P32_SPLITK", bad);
        assert!(
            matches!(
                prepare(&net, &weights, &bias),
                Err(tensil::Error::Invalid(_))
            ),
            "TENSIL_P32_SPLITK={bad:?} prepared"
        );
    }
    let mut splits = Vec::new();
    for parts in [4, 7] {
        std::env::set_var("TENSIL_P32_SPLITK", parts.to_string());
        splits.push((parts, prepare(&net, &weights, &bias)?));
    }

    let (mut xb, mut hb, mut rb) = (
        net.x.reserve(device)?,
        net.h.reserve(device)?,
        net.r.reserve(device)?,
    );
    let mut ob = [
        stock_outs[0].reserve(device)?,
        stock_outs[1].reserve(device)?,
        stock_outs[2].reserve(device)?,
    ];
    let mut run = |(plan, ws, outs): (&PreparedRows, &mut Workspace, &[RowOutput<2>; 3]),
                   n: usize| {
        let xs: Vec<f32> = (0..n * 1536).map(|i| sample(i, 5)).collect();
        let hs: Vec<f32> = (0..n * 8960).map(|i| sample(i, 6)).collect();
        let rs: Vec<f32> = (0..n * 1536).map(|i| sample(i, 7)).collect();
        xb.fill([n, 1536], |i| xs[i])?;
        hb.fill([n, 8960], |i| hs[i])?;
        rb.fill([n, 1536], |i| rs[i])?;
        device.bf16_route(true);
        let [a, b, c] = &mut ob;
        plan.run(
            ws,
            [net.x.bind(&xb), net.h.bind(&hb), net.r.bind(&rb)],
            [outs[0].bind(a), outs[1].bind(b), outs[2].bind(c)],
        )?;
        let got: Vec<Vec<f32>> = ob
            .iter_mut()
            .map(|o| o.read().map(|v| v.to_vec()))
            .collect::<Result<_, _>>()?;
        let route = device.bf16_route(true).unwrap();
        Ok::<_, tensil::Error>((got, route, xs, hs, rs))
    };

    for (parts, (split, split_ws, split_outs)) in &mut splits {
        std::env::set_var("TENSIL_P32_SPLITK", parts.to_string());
        for n in [31, 33] {
            let (want, _, ..) = run((&stock, &mut stock_ws, &stock_outs), n)?;
            let (got, route, ..) = run((split, split_ws, split_outs), n)?;
            assert_eq!(
                counter(&route, "p32_splitk_dispatches"),
                Some(0),
                "rows {n}: {route}"
            );
            let bits = |v: &[Vec<f32>]| v.iter().flatten().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "N={parts}, rows {n}");
        }

        let (want, ..) = run((&stock, &mut stock_ws, &stock_outs), 32)?;
        let (got, route, xs, hs, rs) = run((split, split_ws, split_outs), 32)?;
        assert_eq!(
            counter(&route, "p32_splitk_parts"),
            Some(*parts as usize),
            "{route}"
        );
        assert_eq!(counter(&route, "p32_splitk_dispatches"), Some(3), "{route}");
        assert_eq!(counter(&route, "p32_splitk_fused_adds"), Some(3), "{route}");
        let (again, ..) = run((split, split_ws, split_outs), 32)?;
        for (a, b) in got.iter().zip(&again) {
            assert!(
                a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()),
                "N={parts}: split runs differ"
            );
        }

        // (input, inputs, weights, width, added value of row r column c)
        let x64 = |v: &[f32]| v.iter().map(|&f| f64::from(f)).collect::<Vec<_>>();
        let (xd, hd, rd) = (x64(&xs), x64(&hs), x64(&rs));
        let cases: [(
            &[f64],
            usize,
            &[f64],
            usize,
            Box<dyn Fn(usize, usize) -> f64>,
        ); 3] = [
            (
                &xd,
                1536,
                &weights[0].1,
                256,
                Box::new(|_, c| f64::from(bias[c])),
            ),
            (
                &xd,
                1536,
                &weights[1].1,
                1536,
                Box::new(|r, c| xd[r * 1536 + c]),
            ),
            (
                &hd,
                8960,
                &weights[2].1,
                1536,
                Box::new(|r, c| rd[r * 1536 + c]),
            ),
        ];
        for (out, (input, k, w, width, add)) in cases.iter().enumerate() {
            for row in 0..32 {
                let xr = &input[row * k..][..*k];
                for c in 0..*width {
                    let (mut sum, mut scale) = (add(row, c), add(row, c).abs());
                    for (a, b) in xr.iter().zip(&w[c * k..][..*k]) {
                        sum += a * b;
                        scale += (a * b).abs();
                    }
                    let (s, u) = (
                        f64::from(got[out][row * width + c]),
                        f64::from(want[out][row * width + c]),
                    );
                    let bound = scale * 2f64.powi(-17);
                    assert!(
                    (s - sum).abs() <= bound && (s - u).abs() <= 2. * bound,
                    "N={parts}, output {out}, row {row}, column {c}: split {s:e}, unsplit {u:e}, fp64 {sum:e}"
                );
                }
            }
        }
    }
    Ok(())
}
