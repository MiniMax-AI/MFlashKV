use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=kvcache_pm.map");
    println!("cargo:rerun-if-changed=kvcache_pm_macos.exp");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    // Hide all internal Rust/prost symbols in cdylib; export only `pm_*` C ABI.
    if target_os == "linux" {
        let map_path = manifest_dir.join("kvcache_pm.map");
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            map_path.display()
        );
    } else if target_os == "macos" {
        let exp_path = manifest_dir.join("kvcache_pm_macos.exp");
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,-exported_symbols_list,{}",
            exp_path.display()
        );
    }
}
