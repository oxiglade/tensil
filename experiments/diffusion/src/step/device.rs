use tensil::Device;

pub(super) fn snapshot(device: Device, name: &str, values: &[f32]) -> crate::Result<()> {
    if let Some(dir) = std::env::var_os("DIFFUSION_SNAPSHOTS") {
        assert!(values.iter().all(|v| v.is_finite()), "{name}");
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(
            std::path::Path::new(&dir).join(format!("{device:?}.{name}.f32")),
            bytes,
        )?;
    }
    Ok(())
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux", target_arch = "x86_64")
))]
fn check(device: Device) -> crate::Result<()> {
    use super::{chain, clip, vae};
    clip::check_clip::<7>(device)?;
    clip::check_clip::<77>(device)?;
    vae::check_vae(device)?;
    chain::check_chain::<7>(device)?;
    chain::check_chain::<77>(device)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires all diffusion fixtures and Metal"]
fn metal() -> crate::Result<()> {
    check(Device::Metal)
}

#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
#[test]
#[ignore = "requires all diffusion fixtures and CUDA"]
fn cuda() -> crate::Result<()> {
    check(Device::Cuda)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires generate_chain.py --large and Metal"]
fn large_metal() -> crate::Result<()> {
    super::chain::check_large(Device::Metal)
}

#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
#[test]
#[ignore = "requires generate_chain.py --large and CUDA"]
fn large_cuda() -> crate::Result<()> {
    super::chain::check_large(Device::Cuda)
}
