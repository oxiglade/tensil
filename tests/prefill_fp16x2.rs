#![cfg(all(feature = "metal", target_os = "macos"))]

use std::io::Write;
use std::process::Command;
use tensil::{Device, Dim, Input, Linear, Outputs, Tensor};

// TENSIL_M5_PREFILL_GEMM is read once per process, so each test reruns this binary for its one case on
// the M5 Max route, once without the switch and once with it. An MLP input with an Inf in one row and a
// NaN in another has no FP16 row scale, so the fp16x2 call must run the default kernel's code and write
// the default bits, also when its output reuses the input's slot. Finite rows, including ones whose row
// scales shift by more than 127, must stay within the two planes' error.
const CHILD: &str = "TENSIL_PREFILL_FP16X2_CHILD";

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 1024. - 2.
}

fn weight_bits(rows: usize, cols: usize, salt: u32) -> Vec<u16> {
    (0..rows * cols)
        .map(|i| ((sample(i, salt) / 64.).to_bits() >> 16) as u16)
        .collect()
}

fn weights(rows: usize, cols: usize, salt: u32) -> Result<Linear, tensil::Error> {
    Linear::dense_bf16([rows, cols], weight_bits(rows, cols, salt))
}

fn counter(route: &str, name: &str) -> usize {
    let at = route.find(&format!("\"{name}\":")).expect(name) + name.len() + 3;
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    route[at..at + digits].parse().unwrap()
}

// The down-only case's input, with 23 significant bits so the low plane is never zero: row 4 near
// 2^-120, row 9 near 2^100, and in the third run a value of 0x1.ffep127 in row 2, which rounds its
// high plane to 2^15 and so has no row scale.
fn dense_input(i: usize, huge: bool) -> f32 {
    if huge && i == 2 * 8960 + 3 {
        return f32::from_bits(0x7f7ff000);
    }
    (sample(i, 6) + sample(i, 7) / 4096.)
        * match i / 8960 {
            4 => 2f32.powi(-120),
            9 => 2f32.powi(100),
            _ => 1.,
        }
}

// Runs NAME without and with the switch and returns each child's "bits " lines, or None when the
// fp16x2 kernels are unavailable on a device that may lack them.
fn children(name: &str) -> Option<[Vec<String>; 2]> {
    let [off, on] = [false, true].map(|fp16x2| {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args([name, "--exact", "--nocapture", "--test-threads=2"])
            .env(CHILD, "1")
            .env("TENSIL_METAL_ROUTE", "m5max")
            .env_remove("TENSIL_M5_PREFILL_GEMM")
            .env_remove("TENSIL_FP32_GEMM");
        if fp16x2 {
            child.env("TENSIL_M5_PREFILL_GEMM", "fp16x2");
        }
        let out = child.output().unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            out.status.success(),
            "fp16x2 {fp16x2}: {stdout}{}",
            String::from_utf8_lossy(&out.stderr)
        );
        stdout
            .lines()
            .filter_map(|l| l.strip_prefix("bits "))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    });
    if on.is_empty() {
        // Written past the test harness's capture so a passing run shows it too.
        std::io::stdout()
            .write_all(format!("test {name}: skipped, fp16x2 kernels unavailable\n").as_bytes())
            .unwrap();
        return None;
    }
    Some([off, on])
}

// In a child with the switch, whether to skip: the kernels may be missing on a GPU other than M5 Max,
// but never fail their check, and an M5 Max must have them.
fn skip(route: &str) -> bool {
    assert!(!route.contains("\"fp16x2\":\"failed\""), "{route}");
    let passed = route.contains("\"fp16x2\":\"passed\"");
    assert!(
        passed || !route.contains("\"device\":\"Apple M5 Max\""),
        "{route}"
    );
    !passed
}

// In a child, whether prepare's error is the switch reporting its kernels unavailable where skip() allows it.
fn unavailable(error: &tensil::Error) -> bool {
    matches!(error, tensil::Error::Unsupported(m) if m.starts_with("TENSIL_M5_PREFILL_GEMM=fp16x2"))
        && skip(&Device::Metal.bf16_route(true).unwrap())
}

fn values(hex: &str) -> Vec<f32> {
    hex.as_bytes()
        .chunks(8)
        .map(|h| f32::from_bits(u32::from_str_radix(std::str::from_utf8(h).unwrap(), 16).unwrap()))
        .collect()
}

fn hex(v: &[f32]) -> String {
    v.iter().map(|x| format!("{:08x}", x.to_bits())).collect()
}

#[test]
fn non_finite_rows_keep_default_bits() -> Result<(), tensil::Error> {
    if std::env::var_os(CHILD).is_some() {
        return non_finite();
    }
    if let Some([off, on]) = children("non_finite_rows_keep_default_bits") {
        assert_eq!(off.len(), 4, "{off:?}");
        assert_eq!(off, on);
    }
    Ok(())
}

#[test]
fn finite_rows_match_within_bound() -> Result<(), tensil::Error> {
    if std::env::var_os(CHILD).is_some() {
        return finite();
    }
    let Some([off, on]) = children("finite_rows_match_within_bound") else {
        return Ok(());
    };
    assert_eq!((off.len(), on.len()), (3, 3), "{off:?}");
    // The MLP: each output row within 2^-16 of its largest magnitude.
    let (a, b) = (values(&off[0]), values(&on[0]));
    assert_eq!((a.len(), b.len()), (32 * 1536, 32 * 1536));
    for (row, (a, b)) in a.chunks(1536).zip(b.chunks(1536)).enumerate() {
        let max = a.iter().fold(0f32, |m, x| m.max(x.abs()));
        for (x, y) in a.iter().zip(b) {
            assert!(
                (x - y).abs() <= max * 2f32.powi(-16),
                "mlp row {row}: {x:e} vs {y:e}"
            );
        }
    }
    // Down alone: each output within 2^-20 of the sum of its products' magnitudes, which one plane
    // misses. Row 4's low plane is an FP32 subnormal a device may flush, so it gets 2^-16.
    let (a, b) = (values(&off[1]), values(&on[1]));
    let w: Vec<f64> = weight_bits(1536, 8960, 5)
        .iter()
        .map(|&h| f64::from(f32::from_bits(u32::from(h) << 16)))
        .collect();
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let (row, col) = (i / 1536, i % 1536);
        let sum: f64 = (0..8960)
            .map(|k| (f64::from(dense_input(row * 8960 + k, false)) * w[col * 8960 + k]).abs())
            .sum();
        assert!(
            x.is_finite()
                && f64::from((x - y).abs()) <= sum * 2f64.powi(if row == 4 { -16 } else { -20 }),
            "down row {row}, column {col}: {x:e} vs {y:e}, sum {sum:e}"
        );
    }
    // A row near 2^128 sends the call to the default kernel's code.
    assert_eq!(off[2], on[2]);
    Ok(())
}

fn non_finite() -> Result<(), tensil::Error> {
    let fp16x2 = std::env::var_os("TENSIL_M5_PREFILL_GEMM").is_some();
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    // A computed input lets the product take the input's slot, so the call writes through a copy.
    let xt = &Tensor::input(&x) * 0.5;
    let gate = xt.project(&weights(8960, 1536, 1)?)?;
    let up = xt.project(&weights(8960, 1536, 2)?)?;
    let down = (&gate.silu() * &up)?.project(&weights(1536, 8960, 3)?)?;
    let mut outputs = Outputs::new();
    let y = outputs.request(&down);
    let plan = match outputs.prepare(&mut ws) {
        Err(e) if fp16x2 && unavailable(&e) => return Ok(()),
        plan => plan?,
    };
    let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
    for rows in [32, 512] {
        xb.fill([rows, 1536], |i| match i {
            i if i == 3 * 1536 + 100 => f32::INFINITY,
            i if i == 17 * 1536 + 7 => f32::NAN,
            i => sample(i, 4),
        })?;
        device.bf16_route(true);
        plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
        // The GPU counts fallbacks, so the route is read once the output is.
        let out = yb.read()?.to_vec();
        let route = device.bf16_route(true).unwrap();
        if fp16x2 && skip(&route) {
            return Ok(());
        }
        let ran = ["fp16x2_swiglu", "fp16x2_down", "fp16x2_fallbacks"].map(|n| counter(&route, n));
        assert_eq!(
            ran,
            if fp16x2 { [1, 1, 2] } else { [0, 0, 0] },
            "rows {rows}: {route}"
        );
        assert_eq!(out.len(), rows * 1536);
        assert!(out.iter().any(|v| v.is_nan()) && out.iter().any(|v| v.is_finite()));
        let hash = out.iter().fold(0xcbf29ce484222325u64, |h, v| {
            (h ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3)
        });
        println!("bits {rows} {hash:016x}");
        println!("bits {rows} {:08x}", out[1536 * 31 + 5].to_bits());
    }
    Ok(())
}

fn finite() -> Result<(), tensil::Error> {
    let fp16x2 = std::env::var_os("TENSIL_M5_PREFILL_GEMM").is_some();
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let rows = Dim::dynamic(1..=512)?;
    let (x, a) = (Input::new((rows, 1536))?, Input::new((rows, 8960))?);
    let xt = Tensor::input(&x);
    let gate = xt.project(&weights(8960, 1536, 1)?)?;
    let up = xt.project(&weights(8960, 1536, 2)?)?;
    let mut outputs = Outputs::new();
    let y = outputs.request(&(&gate.silu() * &up)?.project(&weights(1536, 8960, 3)?)?);
    let mlp = match outputs.prepare(&mut ws) {
        Err(e) if fp16x2 && unavailable(&e) => return Ok(()),
        plan => plan?,
    };
    let mut outputs = Outputs::new();
    let z = outputs.request(&Tensor::input(&a).project(&weights(1536, 8960, 5)?)?);
    let down = match outputs.prepare(&mut ws) {
        Err(e) if fp16x2 && unavailable(&e) => return Ok(()),
        plan => plan?,
    };
    let (mut xb, mut ab) = (x.reserve(device)?, a.reserve(device)?);
    let (mut yb, mut zb) = (y.reserve(device)?, z.reserve(device)?);
    xb.fill([32, 1536], |i| sample(i, 4) + sample(i, 7) / 4096.)?;
    let check = |route: String, expected: [usize; 3]| {
        if fp16x2 && skip(&route) {
            return false;
        }
        let ran = ["fp16x2_swiglu", "fp16x2_down", "fp16x2_fallbacks"].map(|n| counter(&route, n));
        assert_eq!(ran, if fp16x2 { expected } else { [0; 3] }, "{route}");
        true
    };
    device.bf16_route(true);
    mlp.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
    let out = yb.read()?.to_vec();
    if !check(device.bf16_route(true).unwrap(), [1, 1, 0]) {
        return Ok(());
    }
    println!("bits {}", hex(&out));
    for huge in [false, true] {
        ab.fill([32, 8960], |i| dense_input(i, huge))?;
        down.run(&mut ws, [a.bind(&ab)], [z.bind(&mut zb)])?;
        let out = zb.read()?.to_vec();
        check(device.bf16_route(true).unwrap(), [0, 1, huge as usize]);
        println!("bits {}", hex(&out));
    }
    Ok(())
}
