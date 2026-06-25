use std::path::PathBuf;

fn main() {
    // Use a vendored protoc binary so the build needs no system-level protobuf
    // compiler. This keeps `cargo build` self-contained on fresh machines.
    let protoc: PathBuf = protoc_bin_vendored::protoc_bin_path().expect("vendored protoc binary");
    std::env::set_var("PROTOC", protoc);

    tonic_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_protos(&["proto/ganglion.proto"], &["proto"])
        .expect("failed to compile ganglion.proto");

    println!("cargo:rerun-if-changed=proto/ganglion.proto");
    println!("cargo:rerun-if-changed=build.rs");
}
