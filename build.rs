use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/metal/backend.mm");
    println!("cargo:rerun-if-changed=src/metal/bf16_attention.inc");
    println!("cargo:rerun-if-changed=src/metal/bf16_gemm.inc");
    println!("cargo:rerun-if-changed=src/metal/gemv.inc");
    println!("cargo:rerun-if-changed=src/metal/mlp_geometry.inc");
    println!("cargo:rerun-if-changed=src/metal/prefill.inc");
    println!("cargo:rustc-check-cfg=cfg(tensil_metal)");
    println!("cargo:rustc-check-cfg=cfg(tensil_source_cache)");
    println!("cargo:rustc-check-cfg=cfg(tensil_post_qkv)");
    println!("cargo:rustc-check-cfg=cfg(tensil_metal_counters)");
    println!("cargo:rustc-check-cfg=cfg(tensil_metal_test_hooks)");
    println!("cargo:rustc-check-cfg=cfg(tensil_cuda)");
    println!("cargo:rustc-check-cfg=cfg(tensil_cubecl)");
    println!("cargo:rustc-check-cfg=cfg(tensil_p32_down)");
    println!("cargo:rustc-check-cfg=cfg(tensil_sm75_fast)");
    let os = env::var("CARGO_CFG_TARGET_OS");
    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some()
        && os.as_deref() == Ok("linux")
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64");
    if cuda {
        println!("cargo:rustc-cfg=tensil_cuda");
    }
    let metal = env::var_os("CARGO_FEATURE_METAL").is_some() && os.as_deref() == Ok("macos");
    let cubecl = env::var_os("CARGO_FEATURE_CUBECL").is_some();
    if (cuda || metal) && cubecl {
        println!("cargo:rustc-cfg=tensil_cubecl");
    }
    let sm61 = cuda && env::var_os("CARGO_FEATURE_CUDA_SM61_SPLIT").is_some();
    let sm75 = cuda && env::var_os("CARGO_FEATURE_CUDA_SM75_FAST").is_some();
    if cubecl && (sm61 || sm75) {
        println!("cargo:rustc-cfg=tensil_p32_down");
    }
    if cubecl && sm75 {
        println!("cargo:rustc-cfg=tensil_sm75_fast");
    }
    if !cubecl && sm61 {
        println!("cargo:warning=cuda-sm61-split is inactive without cubecl");
    }
    if !cubecl && sm75 {
        println!("cargo:warning=cuda-sm75-fast is inactive without cubecl");
    }
    if !metal {
        return;
    }
    println!("cargo:rustc-cfg=tensil_metal");
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let obj = dir.join("metal.o");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let arch = if arch == "aarch64" { "arm64" } else { &arch };
    let mut clang = Command::new("xcrun");
    clang.args(["--sdk", "macosx", "clang++"]);
    if arch == "arm64" && !cubecl {
        println!("cargo:rustc-cfg=tensil_source_cache");
        println!("cargo:rerun-if-changed=src/metal/source_cache.inc");
        println!("cargo:rustc-link-lib=framework=Security");
        clang.arg("-DTENSIL_SOURCE_CACHE");
    }
    println!("cargo:rerun-if-env-changed=TENSIL_METAL_COUNTERS");
    if env::var("TENSIL_METAL_COUNTERS").as_deref() == Ok("1") {
        clang.arg("-DTENSIL_METAL_COUNTERS");
        println!("cargo:rustc-cfg=tensil_metal_counters");
    }
    println!("cargo:rerun-if-env-changed=TENSIL_METAL_TEST_HOOKS");
    if env::var("TENSIL_METAL_TEST_HOOKS").as_deref() == Ok("1") {
        clang.arg("-DTENSIL_METAL_TEST_HOOKS");
        println!("cargo:rustc-cfg=tensil_metal_test_hooks");
    }
    assert!(clang
        .args([
            "-arch",
            arch,
            "-std=c++17",
            "-fobjc-arc",
            "-O2",
            "-c",
            "src/metal/backend.mm",
            "-o"
        ])
        .arg(&obj)
        .status()
        .expect("Xcode command-line tools required")
        .success());
    assert!(Command::new("xcrun")
        .args(["ar", "rcs"])
        .arg(dir.join("libtensil_metal.a"))
        .arg(obj)
        .status()
        .unwrap()
        .success());
    println!("cargo:rustc-link-search=native={}", dir.display());
    for lib in [
        "static=tensil_metal",
        "objc",
        "c++",
        "framework=Foundation",
        "framework=CoreFoundation",
        "framework=IOKit",
        "framework=Metal",
    ] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
