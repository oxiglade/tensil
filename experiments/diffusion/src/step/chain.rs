use super::{clip, vae, Model};
use crate::{prepare, weights, Result, ALLOCS};
use std::path::Path;
use tensil::{Device, Input, Outputs};

fn max_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f32::max)
}

#[test]
#[ignore = "requires CLIP, VAE and generate_chain.py fixtures"]
fn tokens_to_rgb() -> Result<()> {
    check_chain::<7>(Device::Scalar)
}

#[test]
#[ignore = "requires generate_clip.py and generate_chain.py with --prompt, plus VAE fixtures"]
fn prompt_to_rgb() -> Result<()> {
    check_chain::<77>(Device::Scalar)
}

pub(super) fn check_chain<const N: usize>(device: Device) -> Result<()> {
    let (prefix, rgb_limit) = if N == 77 {
        ("prompt-", 1.1e-5)
    } else {
        ("", 1e-5)
    };
    check::<N>(device, prefix, [6, 10], 7e-5, rgb_limit)
}

#[test]
#[ignore = "requires generate_chain.py --large"]
fn large_latent_to_rgb() -> Result<()> {
    check_large(Device::Scalar)
}

pub(super) fn check_large(device: Device) -> Result<()> {
    check::<77>(device, "large-", [64, 64], 1.8e-4, 2.2e-5)
}

fn check<const N: usize>(
    device: Device,
    prefix: &str,
    [h, w]: [usize; 2],
    latent_limit: f32,
    rgb_limit: f32,
) -> Result<()> {
    let clip_prefix = if N == 77 { "prompt-" } else { "" };
    let shape = [1, 4, h, w];
    let image_shape = [1, 3, 2 * h, 2 * w];
    let mut reference = Model(weights(Path::new(&format!(
        "target/{prefix}chain.safetensors"
    )))?);
    let initial = reference.take("initial", shape);
    let (mut encoder, [u, c]) = clip::fixture::<N>(clip_prefix)?;
    let ids = Input::new([2, N])?;
    let mut outputs = Outputs::new();
    let hidden = outputs.request(&clip::encode(&mut encoder, &ids)?);
    let mut encode = outputs.prepare_in(device.workspace()?)?;
    let mut tokens = ids.reserve(device)?;
    let mut text = hidden.reserve(device)?;

    let mut net = prepare(device, Path::new("target/unet.safetensors"), N, shape)?;
    let mut x = net.latent.reserve(device)?;
    let mut states = net.reserve(device)?;
    let mut copied_text = net.text.reserve(device)?;

    let mut decoder = Model(weights(Path::new("target/vae.safetensors"))?);
    let latent = Input::new(shape)?;
    let mut outputs = Outputs::new();
    let rgb = outputs.request(&vae::decode(&mut decoder, &latent)?);
    let mut decode = outputs.prepare_in(device.workspace()?)?;
    let mut copied_latent = latent.reserve(device)?;
    let mut image = rgb.reserve(device)?;

    let mut run = |name: &str, batch: [[u32; N]; 2], copy: bool| -> Result<_> {
        let before = ALLOCS.get();
        tokens.fill([2, N], |i| batch[i / N][i % N])?;
        x.fill(shape, |i| initial[i])?;
        text.fill([2, N, 32], |_| f32::NAN)?;
        for buf in states.iter_mut().flatten() {
            buf.fill(shape, |_| f32::NAN)?;
        }
        image.fill(image_shape, |_| f32::NAN)?;
        encode.run([ids.bind(&tokens)], [hidden.bind(&mut text)])?;
        let ctx = if copy {
            let values = text.read()?;
            copied_text.fill([2, N, 32], |i| values[i])?;
            text.fill([2, N, 32], |_| f32::NAN)?;
            &copied_text
        } else {
            &text
        };
        net.trajectory(&x, ctx, &mut states)?;
        let last = &mut states[5][3];
        let input = if copy {
            let values = last.read()?;
            copied_latent.fill(shape, |i| values[i])?;
            last.fill(shape, |_| f32::NAN)?;
            &copied_latent
        } else {
            &*last
        };
        decode.run([latent.bind(input)], [rgb.bind(&mut image)])?;
        let pixels = image.read()?;
        let mut gap = 0f32;
        for [u, c, _, _] in &mut states {
            gap = gap.max(max_error(u.read()?, c.read()?));
        }
        let values = if copy {
            copied_latent.read()?
        } else {
            states[5][3].read()?
        };
        assert!(values.iter().chain(pixels.iter()).all(|v| v.is_finite()));
        assert_eq!(ALLOCS.get(), before);
        let result = (values.to_vec(), pixels.to_vec(), gap);
        if !copy && std::env::var_os("DIFFUSION_SNAPSHOTS").is_some() {
            let stage = if prefix == "large-" {
                format!("{N}.large.chain.{name}")
            } else {
                format!("{N}.chain.{name}")
            };
            let save = |suffix: &str, data: &[f32]| {
                super::device::snapshot(device, &format!("{stage}.{suffix}"), data)
            };
            save("hidden", text.read()?)?;
            for (i, row) in states.iter_mut().enumerate() {
                for (role, buf) in ["u", "c", "guided", "latent"].into_iter().zip(row) {
                    save(&format!("call{}.{role}", i + 1), buf.read()?)?;
                }
            }
            save("rgb", pixels)?;
        }
        Ok(result)
    };
    let bits = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits()))
    };
    let mut pair = |name: &str, batch| -> Result<_> {
        let (values, pixels, gap) = run(name, batch, false)?;
        let (copied, image, _) = run(name, batch, true)?;
        assert!(bits(&values, &copied) && bits(&pixels, &image));
        Ok((values, pixels, gap))
    };
    let mut check = |name: &str, batch| -> Result<_> {
        let (values, pixels, gap) = pair(name, batch)?;
        let expected = reference.take(&format!("{name}.latent"), shape);
        let decoded = reference.take(&format!("{name}.rgb"), image_shape);
        let unscaled = reference.take(&format!("{name}.unscaled"), image_shape);
        let dx = max_error(&values, &expected);
        let dy = max_error(&pixels, &decoded);
        let wrong = max_error(&pixels, &unscaled);
        let pixel = |x: f32| ((x * 0.5 + 0.5).clamp(0., 1.) * 255.).round_ties_even() as u8;
        let matched = pixels
            .iter()
            .zip(decoded)
            .filter(|(a, b)| pixel(**a) == pixel(*b))
            .count();
        println!(
            "{prefix}{name}: latent={dx:e} rgb={dy:e} unscaled={wrong:e} max|c-u|={gap:e} u8={matched}/{}", pixels.len()
        );
        assert!(dx <= latent_limit && dy <= rgb_limit && wrong > rgb_limit);
        assert_eq!(gap == 0., name == "duplicated");
        Ok((values, pixels))
    };
    let (values, pixels) = check("original", [u, c])?;
    for (name, batch) in [("duplicated", [u, u]), ("swapped", [c, u])] {
        let (_, changed) = check(name, batch)?;
        assert!(max_error(&pixels, &changed) > rgb_limit);
    }
    if N == 77 {
        let mut pad = c;
        pad[40] = 999;
        let (_, changed) = check("pad", [u, pad])?;
        let short = reference.take("short.rgb", image_shape);
        let pad_effect = max_error(&pixels, &changed);
        let truncated = max_error(&pixels, &short);
        println!("pad change={pad_effect:e} short context={truncated:e}");
        assert!(pad_effect > rgb_limit && truncated > rgb_limit);
    }
    let (replay, image, _) = pair("replay", [u, c])?;
    assert!(bits(&values, &replay) && bits(&pixels, &image));
    assert!(reference.0.is_empty());
    Ok(())
}
