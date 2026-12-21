use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=pm.proto");
    println!("cargo:rerun-if-changed=csrc/pm_rdma.c");
    println!("cargo:rerun-if-changed=csrc/pm_rdma.h");

    prost_build::compile_protos(&["pm.proto"], &["."]).expect("failed to compile proto");

    if env::var("CARGO_FEATURE_RDMA").is_err() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        panic!("feature `rdma` is only supported on Linux with libibverbs");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("pm_rdma.o");
    let lib_path = out_dir.join("libpm_rdma.a");

    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let status = Command::new(&cc)
        .args([
            "-O3",
            "-fPIC",
            "-fvisibility=hidden",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-c",
            "csrc/pm_rdma.c",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke C compiler `{cc}`: {e}"));
    assert!(status.success(), "compiling csrc/pm_rdma.c failed");

    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let status = Command::new(&ar)
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke `{ar}`: {e}"));
    assert!(status.success(), "archiving libpm_rdma.a failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=pm_rdma");
    println!("cargo:rustc-link-lib=ibverbs");
    println!("cargo:rustc-link-lib=pthread");
}
