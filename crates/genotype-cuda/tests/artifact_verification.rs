use std::path::{Path, PathBuf};

#[path = "../../../native/cuda-build/artifact_verification.rs"]
mod artifact_verification;

const INCORRECT_SHA256: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const TRACKED_KERNEL_ARTIFACTS: [(&str, &str); 4] = [
    (
        "crates/genotype-cuda/native/packed8_kernel.cu",
        "8e5a8951b3cbd19d78783f97124ab47b663df531ea506ef22b7a03a634c3bb2a",
    ),
    (
        "crates/genotype-cuda/native/packed8_kernel.compute_70.ptx",
        "0f0bc8dfa9edf185082b3c777a211626bbaf61c5da47231be632ce05e77a4c32",
    ),
    (
        "crates/compute-cuda/native/firth_components_kernel.cu",
        "17d715a55ed3b46f717ed9bcb8c745181daf13891b4118817d697ca08a5adcb0",
    ),
    (
        "crates/compute-cuda/native/firth_components_kernel.compute_70.ptx",
        "b16af64ec2b3a0fb5c72f07e9fd55e7c1eb09d8e7c90ac4b149bf0372731c7b8",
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
