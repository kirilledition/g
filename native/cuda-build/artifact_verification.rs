use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};

const OPENXLA_API_HEADER_SHA256: &str = "1426ea8206a1b9f1824f460572ea731665eb7cb9def1f0fc166b13df4b955ad0";
const OPENXLA_C_API_HEADER_SHA256: &str = "9847993912aa1aadb2dac4af16eeb9d8bae3f470905b519977d1d09b3f37eedf";
const OPENXLA_FFI_HEADER_SHA256: &str = "0878473a1ee35fdd9ff15424d46a44602fb53019f0d0a9f5117abdb386c35129";

pub(crate) fn verify_openxla_headers(openxla_directory: &Path) -> Result<(), String> {
    verify_sha256(
        &openxla_directory.join("xla/ffi/api/api.h"),
        OPENXLA_API_HEADER_SHA256,
        "vendored OpenXLA FFI header",
    )?;
    verify_sha256(
        &openxla_directory.join("xla/ffi/api/c_api.h"),
        OPENXLA_C_API_HEADER_SHA256,
        "vendored OpenXLA FFI header",
    )?;
    verify_sha256(
        &openxla_directory.join("xla/ffi/api/ffi.h"),
        OPENXLA_FFI_HEADER_SHA256,
        "vendored OpenXLA FFI header",
    )
}

pub(crate) fn verify_sha256(path: &Path, expected_sha256: &str, artifact_description: &str) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|error| format!("read {artifact_description} {}: {error}", path.display()))?;
    let mut observed_sha256 = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(observed_sha256, "{byte:02x}").expect("writing to a String cannot fail");
    }
    if observed_sha256 == expected_sha256 {
        return Ok(());
    }

    Err(format!(
        "{artifact_description} {} changed without a regenerated and reviewed provenance hash: expected sha256:{expected_sha256}, observed sha256:{observed_sha256}",
        path.display()
    ))
}
