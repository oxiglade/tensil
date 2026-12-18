#![cfg(all(tensil_metal_test_hooks, not(tensil_cubecl)))]

use tensil::{Device, Dim, Input, Outputs, Tensor};

const WIDTH: usize = 1536;

fn mix(i: u32) -> u32 {
    let mut h = i.wrapping_mul(0x9e3779b1);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85ebca6b);
    h ^ (h >> 13)
}

fn grid<const N: usize>(
    eps: f32,
    generated: bool,
    seed: &mut u64,
    bits: &mut Vec<u8>,
) -> Result<(), tensil::Error> {
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let mut requests = Outputs::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for _ in 0..N {
        let rows = if N == 1 {
            Dim::dynamic(1..=512)?
        } else {
            1.into()
        };
        let x = Input::new((rows, WIDTH))?;
        let y = requests.request(&Tensor::input(&x).rms_norm(1, eps)?);
        let src = x.reserve(device)?;
        let dst = y.reserve(device)?;
        inputs.push((x, src));
        outputs.push((y, dst));
    }
    let mut inputs: [_; N] = inputs.try_into().ok().unwrap();
    let mut outputs: [_; N] = outputs.try_into().ok().unwrap();
    let before = device.bf16_route(true).unwrap();
    let plan = requests.prepare(&mut ws)?;
    let route = device.bf16_route(true).unwrap();
    let fail = std::env::var_os("TENSIL_TEST_RMS_FAIL").is_some();
    let fallbacks = |s: &str| {
        let (_, map) = s.split_once(r#""implementation_fallbacks":{"#).unwrap();
        let (counts, _) = map.split_once('}').unwrap();
        counts
            .strip_prefix(r#""rms_single":"#)
            .map_or(0, |n| n.parse::<usize>().unwrap())
    };
    assert_eq!(
        fallbacks(&route) - fallbacks(&before),
        if fail { N } else { 0 }
    );
    for t in 0..if N == 1 { 410 } else { 2 } {
        let rows = match t {
            408 => 32,
            409 => 512,
            _ => 1,
        };
        for (slot, (_, src)) in inputs.iter_mut().enumerate() {
            src.fill([rows, WIDTH], |i| {
                if N != 1 {
                    let h = mix(((t * N + slot) * WIDTH + i) as u32);
                    return h as i32 as f32 * if t == 0 { 1e-9 } else { 1e-12 };
                }
                if t >= 400 {
                    return match t {
                        400 => 0.,
                        401 if i == 19 => f32::INFINITY,
                        402 if i == 1535 => f32::from_bits(0x7fc0abcd),
                        403 => 1e30,
                        404 => 1e-30,
                        405 => f32::from_bits(i as u32),
                        406 if i == 700 => f32::NEG_INFINITY,
                        407 if i == 0 => -0.,
                        408 | 409 => mix(i as u32) as i32 as f32 * 1e-9,
                        _ => i as f32 / 1234.,
                    };
                }
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                ((*seed >> 40) as f32 / 16777216. - 0.5)
                    * [1.0, 1e-4, 1e-3, 3e-4][t % 4]
                    * (1.0 + (*seed % 7) as f32)
            })?;
        }
        plan.run(
            &mut ws,
            inputs.each_ref().map(|(x, b)| x.bind(b)),
            outputs.each_mut().map(|(y, b)| y.bind(b)),
        )?;
        let route = device.bf16_route(true).unwrap();
        let want = if rows > 1 {
            r#""kernel:rms_ordered":[1,0]"#.into()
        } else if generated {
            format!(r#""kernel:rms_single":[0,{N}]"#)
        } else {
            format!(r#""kernel:rms_single":[{N},0]"#)
        };
        assert!(
            route.contains(&format!(r#""implementations":{{{want}}}"#)),
            "{route}"
        );
        assert!(route.contains(r#""missing_implementation":0"#), "{route}");
        for (_, dst) in &mut outputs {
            assert_eq!(dst.shape(), Some([rows, WIDTH]));
            bits.extend(dst.read()?.iter().flat_map(|x| x.to_le_bytes()));
        }
    }
    Ok(())
}

fn check_plan(rows: Dim, single: Option<&str>) -> Result<(), tensil::Error> {
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let mut outputs = Outputs::new();
    let x = Input::new((rows, WIDTH))?;
    let y = outputs.request(&Tensor::input(&x).rms_norm(1, 1e-6)?);
    let plan = outputs.prepare(&mut ws)?;
    if let Some(kernel) = single {
        let mut src = x.reserve(device)?;
        src.fill([1, WIDTH], |i| i as f32)?;
        let mut dst = y.reserve(device)?;
        device.bf16_route(true);
        plan.run(&mut ws, [x.bind(&src)], [y.bind(&mut dst)])?;
        let route = device.bf16_route(true).unwrap();
        assert!(
            route.contains(&format!(r#""implementations":{{"kernel:{kernel}":[1,0]}}"#)),
            "{route}"
        );
    }
    Ok(())
}

#[test]
fn cached_rms_matches_stock() -> Result<(), tensil::Error> {
    use std::env::{remove_var, set_var};
    use std::io::Write;
    use std::process::{Command, Stdio};

    set_var("TENSIL_METAL_ROUTE", "m5max");
    remove_var("TENSIL_TEST_RMS_40");
    remove_var("TENSIL_TEST_RMS_FAIL");
    remove_var("TENSIL_DECODE_RMS");
    remove_var("TENSIL_M5_RMS_SINGLE");
    let device = Device::Metal.bf16_route(false).unwrap();
    let forty = device.contains(r#""gpu_cores":40"#);
    if !forty {
        check_plan(1.into(), Some("rms_single"))?;
    }
    set_var("TENSIL_M5_RMS_SINGLE", "invalid");
    if !forty {
        check_plan(1.into(), None)?;
    }
    set_var("TENSIL_TEST_RMS_40", "1");
    for rows in [1.into(), Dim::dynamic(1..=512)?] {
        assert!(matches!(
            check_plan(rows, None),
            Err(tensil::Error::Unsupported(
                "TENSIL_M5_RMS_SINGLE: expected stock"
            ))
        ));
    }
    for rows in [32.into(), 512.into(), Dim::dynamic(2..=512)?] {
        check_plan(rows, None)?;
    }
    set_var("TENSIL_DECODE_RMS", "staged");
    check_plan(1.into(), Some("rms_single_staged"))?;
    remove_var("TENSIL_DECODE_RMS");
    let mut reference = Vec::new();
    for mode in ["stock", "generated", "failed install"] {
        if mode != "stock" {
            remove_var("TENSIL_M5_RMS_SINGLE");
        } else {
            set_var("TENSIL_M5_RMS_SINGLE", "stock");
        }
        if mode == "failed install" {
            set_var("TENSIL_TEST_RMS_FAIL", "1");
        }
        let generated = mode == "generated";
        let mut bits = Vec::new();
        let mut seed = 0x9e3779b97f4a7c15;
        for eps in [1e-6, f32::from_bits(1)] {
            grid::<1>(eps, generated, &mut seed, &mut bits)?;
        }
        grid::<2>(1e-6, generated, &mut seed, &mut bits)?;
        grid::<57>(1e-6, generated, &mut seed, &mut bits)?;
        assert_eq!(bits.len(), 12_423_168);
        if mode == "stock" {
            reference = bits;
        } else {
            assert!(bits == reference, "{mode}");
        }
    }
    // The VM can exercise the route, but the measured digest belongs to the physical M5 Max.
    if forty && device.contains(r#""device":"Apple M5 Max""#) {
        let mut child = Command::new("/usr/bin/shasum")
            .args(["-a", "256"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(&reference).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        assert!(output
            .stdout
            .starts_with(b"2d879afb6e9848097c0de69c8d4be31ce6f8bb001e545d5525719464802e558f "));
    }
    Ok(())
}
