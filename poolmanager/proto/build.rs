fn main() {
    println!("cargo:rerun-if-changed=pm.proto");
    prost_build::compile_protos(&["pm.proto"], &["."]).expect("failed to compile proto");
}
