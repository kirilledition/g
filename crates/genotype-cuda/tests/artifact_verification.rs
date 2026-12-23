use std::path::{Path, PathBuf};

#[path = "../../../native/cuda-build/artifact_verification.rs"]
mod artifact_verification;

const INCORRECT_SHA256: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const TRACKED_KERNEL_ARTIFACTS: [(&str, &str); 4] = [
    (
        "crates/genotype-cuda/native/packed8_kernel.cu",
        "196d2adced7267d89fe21feea0174b83d1ef280b15016a680612431c19e254e2",
    ),
    (
        "crates/genotype-cuda/native/packed8_kernel.compute_70.ptx",
        "29d15fbe0fc4d8247937912232ee6e92625e4db0e44afb14a974467c391921a4",
    ),
    (
        "crates/compute-cuda/native/firth_components_kernel.cu",
        "7a638fa5a62baf4c299265269ee804cca14fc781c18f9ccb2d069d4306bd096d",
    ),
    (
        "crates/compute-cuda/native/firth_components_kernel.compute_70.ptx",
        "fc1af67577847918fe5b095c1853b725bd2be12ad5f7cd277a979c6c865c9a46",
    ),
];

fn repository_path(relative_path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(relative_path)
}

#[test]
fn all_tracked_artifacts_match_the_frozen_manifests() {
    artifact_verification::verify_openxla_headers(&repository_path("vendor/openxla"))
        .expect("the vendored OpenXLA headers should match their reviewed hashes");
    for (relative_path, expected_sha256) in TRACKED_KERNEL_ARTIFACTS {
        artifact_verification::verify_sha256(&repository_path(relative_path), expected_sha256, "tracked CUDA artifact")
            .expect("the tracked CUDA artifact should match its reviewed hash");
    }
}

#[test]
fn changed_artifact_is_rejected_with_both_hashes() {
    let artifact_path = repository_path("crates/genotype-cuda/native/packed8_kernel.cu");
    let error = artifact_verification::verify_sha256(&artifact_path, INCORRECT_SHA256, "test artifact")
        .expect_err("a changed artifact should be rejected");

    assert!(error.contains(&artifact_path.display().to_string()));
    assert!(error.contains(&format!("expected sha256:{INCORRECT_SHA256}")));
    assert!(error.contains("observed sha256:"));
    assert!(!error.contains(&format!("observed sha256:{INCORRECT_SHA256}")));
}

#[test]
fn missing_artifact_is_rejected_with_its_path() {
    let artifact_path = repository_path("vendor/openxla/xla/ffi/api/not-vendored.h");
    let error = artifact_verification::verify_sha256(&artifact_path, INCORRECT_SHA256, "test artifact")
        .expect_err("a missing artifact should be rejected");

    assert!(error.contains("read test artifact"));
    assert!(error.contains(&artifact_path.display().to_string()));
}
