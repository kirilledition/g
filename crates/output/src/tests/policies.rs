use std::sync::Arc;

use serde_json::Value;

use super::{
    PRIMARY_PHENOTYPE, TestDirectory, header, planned_run_directories, read_manifest, run_plan, single_chunk_plan,
    test_inputs,
};
use crate::{CurrentRunManifestHeaderInput, OutputManager};

fn assert_legacy_policy_rejected_before_mutation(
    association_mode: g_plan::AssociationMode,
    correction_method: g_plan::BinaryFallbackMethod,
    resolved_gpu_genotype_format: g_plan::GpuGenotypeFormat,
    policy_parent: &str,
    policy_name: &str,
) {
    let directory = TestDirectory::new("legacy-compute-policy");
    let phenotype_names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &phenotype_names);
    let mut initial_plan = run_plan(&directory, &inputs, &phenotype_names, false, 1);
    let initial_plan_value = Arc::get_mut(&mut initial_plan).expect("test plan has one owner");
    initial_plan_value.association_mode = association_mode;
    initial_plan_value.correction.method = correction_method;
    let run_directory = planned_run_directories(&initial_plan).remove(0);
    let new_header =
        || CurrentRunManifestHeaderInput { resolved_gpu_genotype_format, ..header(PRIMARY_PHENOTYPE, &inputs, 1) };
    let mut manager = OutputManager::open(initial_plan, "# test configuration\n".to_string()).expect("manager opens");
    manager.initialize(vec![new_header()], &single_chunk_plan(0..1), false).expect("manager initializes");
    manager.abort().expect("initial manager closes");
    let manifest_path = run_directory.join("run_manifest.json");
    let config_path = run_directory.join("effective_config.toml");
    let original_config_bytes = std::fs::read(&config_path).expect("configuration is readable");
    let compatible_manifest = read_manifest(&run_directory);
    let previous_policy = if policy_name == "linear_dosage_precision_policy" {
        "alt_float64_above_8_bits_v1"
    } else {
        "previous_numerical_policy"
    };
    for replacement in [None, Some(previous_policy)] {
        let mut legacy_manifest = compatible_manifest.clone();
        let policies = legacy_manifest
            .pointer_mut(policy_parent)
            .and_then(Value::as_object_mut)
            .expect("policy parent is an object");
        policies.remove(policy_name).expect("new manifests fingerprint the numerical policy");
        let expected_mismatch = if policy_name == "result_statistic_dtypes" && replacement.is_none() {
            // Legacy QT and current BT declare one scalar type for all four fields.
            policies.insert("result_statistic_dtype".to_string(), Value::String("float32".to_string()));
            "result_statistic_dtype"
        } else {
            if let Some(replacement) = replacement {
                policies.insert(policy_name.to_string(), Value::String(replacement.to_string()));
            }
            policy_name
        };
        legacy_manifest["execution_plan_hash"] = Value::String(
            crate::manifest::build_manifest_value_sha256(&legacy_manifest["execution_plan"])
                .expect("legacy execution plan hashes"),
        );
        let legacy_manifest_bytes = serde_json::to_vec_pretty(&legacy_manifest).expect("legacy manifest serializes");
        std::fs::write(&manifest_path, &legacy_manifest_bytes).expect("legacy manifest is written");
        let mut resume_plan = run_plan(&directory, &inputs, &phenotype_names, true, 1);
        let resume_plan_value = Arc::get_mut(&mut resume_plan).expect("test plan has one owner");
        resume_plan_value.association_mode = association_mode;
        resume_plan_value.correction.method = correction_method;
        let mut resume_manager = OutputManager::open(resume_plan, "# changed numerical policy\n".to_string())
            .expect("legacy manager opens before compatibility validation");
        let error = resume_manager
            .initialize(vec![new_header()], &single_chunk_plan(0..1), false)
            .expect_err("missing or mismatched numerical policy rejects legacy resume");
        assert!(error.to_string().contains(expected_mismatch), "unexpected error: {error}");
        drop(resume_manager);
        assert_eq!(std::fs::read(&manifest_path).expect("manifest remains readable"), legacy_manifest_bytes);
        assert_eq!(std::fs::read(&config_path).expect("configuration remains readable"), original_config_bytes);
    }
}

#[test]
fn every_association_mode_rejects_legacy_input_and_genotype_policies() {
    for association_mode in [g_plan::AssociationMode::Regenie2Linear, g_plan::AssociationMode::Regenie2Binary] {
        for correction_method in
            [g_plan::BinaryFallbackMethod::ScoreOnly, g_plan::BinaryFallbackMethod::FirthApproximate]
        {
            for policy_name in ["genotype_summary_policy", "table_input_dtype", "score_dtype"] {
                assert_legacy_policy_rejected_before_mutation(
                    association_mode,
                    correction_method,
                    g_plan::GpuGenotypeFormat::Packed8,
                    "/execution_plan",
                    policy_name,
                );
            }
        }
    }
}

#[test]
fn linear_resume_rejects_legacy_projection_loco_and_score_status_policies() {
    for policy_name in
        ["linear_projection_policy", "linear_residual_resolution", "linear_loco_policy", "linear_score_status_policy"]
    {
        assert_legacy_policy_rejected_before_mutation(
            g_plan::AssociationMode::Regenie2Linear,
            g_plan::BinaryFallbackMethod::ScoreOnly,
            g_plan::GpuGenotypeFormat::Packed8,
            "/execution_plan/jax_policy",
            policy_name,
        );
    }
}

#[test]
fn linear_output_rejects_legacy_or_incompatible_statistic_types_before_mutation() {
    for format in [g_plan::GpuGenotypeFormat::Packed8, g_plan::GpuGenotypeFormat::Dosage] {
        assert_legacy_policy_rejected_before_mutation(
            g_plan::AssociationMode::Regenie2Linear,
            g_plan::BinaryFallbackMethod::ScoreOnly,
            format,
            "/execution_plan/output_writer",
            "result_statistic_dtypes",
        );
    }
}

#[test]
fn approximate_firth_rejects_legacy_sparsity_policy() {
    assert_legacy_policy_rejected_before_mutation(
        g_plan::AssociationMode::Regenie2Binary,
        g_plan::BinaryFallbackMethod::FirthApproximate,
        g_plan::GpuGenotypeFormat::Packed8,
        "/execution_plan/jax_policy",
        "approximate_firth_sparsity_policy",
    );
}

#[test]
fn score_only_rejects_unbound_parquet_part_policy() {
    assert_legacy_policy_rejected_before_mutation(
        g_plan::AssociationMode::Regenie2Binary,
        g_plan::BinaryFallbackMethod::ScoreOnly,
        g_plan::GpuGenotypeFormat::Packed8,
        "/execution_plan/output_writer",
        "parquet_part_binding",
    );
}

#[test]
fn every_binary_correction_rejects_legacy_null_covariate_and_score_policies() {
    for correction_method in [g_plan::BinaryFallbackMethod::ScoreOnly, g_plan::BinaryFallbackMethod::FirthApproximate] {
        for policy_name in ["binary_null_logistic_policy", "binary_covariate_policy", "binary_score_validity_policy"] {
            assert_legacy_policy_rejected_before_mutation(
                g_plan::AssociationMode::Regenie2Binary,
                correction_method,
                g_plan::GpuGenotypeFormat::Packed8,
                "/execution_plan/jax_policy",
                policy_name,
            );
        }
    }
}

#[test]
fn linear_dosage_resume_rejects_legacy_precision_before_mutation() {
    assert_legacy_policy_rejected_before_mutation(
        g_plan::AssociationMode::Regenie2Linear,
        g_plan::BinaryFallbackMethod::ScoreOnly,
        g_plan::GpuGenotypeFormat::Dosage,
        "/execution_plan/jax_policy",
        "linear_dosage_precision_policy",
    );
}

#[test]
fn binary_dosage_resume_rejects_legacy_precision_before_mutation() {
    for correction_method in [g_plan::BinaryFallbackMethod::ScoreOnly, g_plan::BinaryFallbackMethod::FirthApproximate] {
        assert_legacy_policy_rejected_before_mutation(
            g_plan::AssociationMode::Regenie2Binary,
            correction_method,
            g_plan::GpuGenotypeFormat::Dosage,
            "/execution_plan/jax_policy",
            "binary_dosage_precision_policy",
        );
    }
}

#[test]
fn dosage_precision_policies_match_association_mode_and_resolved_format() {
    let directory = TestDirectory::new("dosage-precision");
    let phenotype_names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &phenotype_names);
    let mut fingerprint_cache = crate::manifest::ManifestFileFingerprintCache::default();
    for association_mode in [g_plan::AssociationMode::Regenie2Linear, g_plan::AssociationMode::Regenie2Binary] {
        for correction_method in
            [g_plan::BinaryFallbackMethod::ScoreOnly, g_plan::BinaryFallbackMethod::FirthApproximate]
        {
            let mut plan = run_plan(&directory, &inputs, &phenotype_names, false, 1);
            let plan = Arc::get_mut(&mut plan).expect("test plan has one owner");
            plan.association_mode = association_mode;
            plan.correction.method = correction_method;
            for (device, format) in [
                (g_plan::Device::Cpu, g_plan::GpuGenotypeFormat::Dosage),
                (g_plan::Device::Gpu, g_plan::GpuGenotypeFormat::Dosage),
                (g_plan::Device::Gpu, g_plan::GpuGenotypeFormat::Packed8),
            ] {
                plan.compute.device = device;
                let mut input = header(PRIMARY_PHENOTYPE, &inputs, 1);
                input.resolved_gpu_genotype_format = format;
                let manifest = crate::manifest::build_current_run_manifest_header_value_with_cache(
                    plan,
                    &input,
                    &mut fingerprint_cache,
                )
                .expect("manifest header builds");
                let writer = &manifest["execution_plan"]["output_writer"];
                match association_mode {
                    g_plan::AssociationMode::Regenie2Linear => {
                        assert!(writer.get("result_statistic_dtype").is_none());
                        assert_eq!(
                            writer["result_statistic_dtypes"],
                            serde_json::json!({
                                "BETA": "float32", "SE": "float32", "CHISQ": "float64", "LOG10P": "float64",
                            })
                        );
                    }
                    g_plan::AssociationMode::Regenie2Binary => {
                        assert_eq!(writer["result_statistic_dtype"], "float32");
                        assert!(writer.get("result_statistic_dtypes").is_none());
                    }
                }
                let policies = &manifest["execution_plan"]["jax_policy"];
                let linear = policies.get("linear_dosage_precision_policy");
                let binary = policies.get("binary_dosage_precision_policy");
                match (association_mode, format) {
                    (g_plan::AssociationMode::Regenie2Linear, g_plan::GpuGenotypeFormat::Dosage) => {
                        assert_eq!(linear, Some(&serde_json::json!("oriented_float64_above_8_bits_v1")));
                        assert!(binary.is_none());
                    }
                    (g_plan::AssociationMode::Regenie2Binary, g_plan::GpuGenotypeFormat::Dosage) => {
                        assert!(linear.is_none());
                        assert_eq!(binary, Some(&serde_json::json!("oriented_float64_above_8_bits_v1")));
                    }
                    (_, g_plan::GpuGenotypeFormat::Packed8) => {
                        assert!(linear.is_none());
                        assert!(binary.is_none());
                    }
                }
            }
        }
    }
}
