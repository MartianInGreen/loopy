use std::{env, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=matvec.comp");
    // Keep the existing macOS Metal workspace build independent of shaderc.
    println!("cargo:rustc-check-cfg=cfg(no_vulkan_shader)");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cfg=no_vulkan_shader");
        return;
    }
    let status = Command::new("glslc")
        .args(["--target-env=vulkan1.1", "-O", "matvec.comp", "-o"])
        .arg(format!("{}/matvec.spv", env::var("OUT_DIR").unwrap()))
        .status()
        .expect("install glslc (shaderc) for the Vulkan backend");
    assert!(status.success(), "matvec.comp compilation failed");
}
