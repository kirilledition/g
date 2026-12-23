use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "../../native/cuda-build/artifact_verification.rs"]
mod artifact_verification;

const KERNEL_SOURCE_SHA256: &str = "7a638fa5a62baf4c299265269ee804cca14fc781c18f9ccb2d069d4306bd096d";
const KERNEL_PTX_SHA256: &str = "fc1af67577847918fe5b095c1853b725bd2be12ad5f7cd277a979c6c865c9a46";

fn main() {
    println!("cargo:rerun-if-changed=../../native/cuda-build/artifact_verification.rs");
    println!("cargo:rerun-if-changed=native/firth_components_ffi.cc");
    println!("cargo:rerun-if-changed=../../native/cuda-driver/cuda_driver.h");
    println!("cargo:rerun-if-changed=native/firth_components_kernel.cu");
    println!("cargo:rerun-if-changed=native/firth_components_kernel.compute_70.ptx");
    println!("cargo:rerun-if-changed=../../vendor/openxla/xla/ffi/api/api.h");
    println!("cargo:rerun-if-changed=../../vendor/openxla/xla/ffi/api/c_api.h");
    println!("cargo:rerun-if-changed=../../vendor/openxla/xla/ffi/api/ffi.h");

    verify_build_artifacts();
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }

    let output_directory = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo must provide OUT_DIR"));
    write_embedded_ptx(&output_directory);

    let mut native_build = cc::Build::new();
    native_build
        .cpp(true)
        .std("c++20")
        .define("NDEBUG", None)
        .include("native")
        .include("../../native/cuda-driver")
        .include(&output_directory)
        .include("../../vendor/openxla")
        .file("native/firth_components_ffi.cc")
        .flag_if_supported("-O3")
        .flag_if_supported("-fPIC")
        .flag_if_supported("-isystem../../vendor/openxla")
        .warnings(true)
        .extra_warnings(true)
        .compile("g_compute_cuda_native");

    println!("cargo:rustc-link-lib=dl");
}

fn verify_build_artifacts() {
    artifact_verification::verify_sha256(
        Path::new("native/firth_components_kernel.cu"),
        KERNEL_SOURCE_SHA256,
        "maintained CUDA source",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    artifact_verification::verify_sha256(
        Path::new("native/firth_components_kernel.compute_70.ptx"),
        KERNEL_PTX_SHA256,
        "checked-in CUDA PTX",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    artifact_verification::verify_openxla_headers(Path::new("../../vendor/openxla"))
        .unwrap_or_else(|error| panic!("{error}"));
}

fn write_embedded_ptx(output_directory: &Path) {
    const RAW_STRING_DELIMITER: &str = "g_cuda_firth";

    let ptx = fs::read_to_string("native/firth_components_kernel.compute_70.ptx")
        .expect("the checked-in compute_70 Firth PTX artifact must be readable");
    let closing_delimiter = format!("){RAW_STRING_DELIMITER}\"");
    assert!(!ptx.contains(&closing_delimiter), "PTX contains the reserved C++ raw-string delimiter");
    let include = format!("R\"{RAW_STRING_DELIMITER}(\n{ptx}\n){RAW_STRING_DELIMITER}\"\n");
    fs::write(output_directory.join("firth_components_kernel_ptx.inc"), include)
        .expect("the generated Firth PTX include must be writable");
}
