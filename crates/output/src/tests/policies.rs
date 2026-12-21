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
    let previous_policy = match policy_name {
        "genotype_summary_policy" => "float64_moments_until_float32_boundary_v1",
        "linear_dosage_precision_policy" => "alt_float64_above_8_bits_v1",
        "binary_covariate_policy" => "centered_scaled_float64_qr_to_float32_v1",
        "binary_dosage_precision_policy" => "oriented_float64_above_8_bits_v1",
        "binary_score_validity_policy" => "reject_uniform_dosages_tiled_float64_score_v2",
        _ => "previous_numerical_policy",
    };
    let mut replacements = vec![None, Some(previous_policy)];
    match policy_name {
        "binary_covariate_policy" => {
            replacements.push(Some("centered_scaled_float64_qr_to_float32_v2"));
            replacements.push(Some("centered_scaled_qr_float64_single_predictor_v3"));
        }
        "binary_score_validity_policy" => replacements.push(Some("weighted_qr_float64_score_v3")),
        _ => {}
    }
    for replacement in replacements {
        let mut legacy_manifest = compatible_manifest.clone();
        let policies = legacy_manifest
            .pointer_mut(policy_parent)
            .and_then(Value::as_object_mut)
            .expect("policy parent is an object");
        policies.remove(policy_name).expect("new manifests fingerprint the numerical policy");
        let expected_mismatch = if policy_name == "result_statistic_dtypes" && replacement.is_none() {
            // Legacy QT and BT declare one scalar type for all four fields.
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
        assert_ne!(legacy_manifest["execution_plan_hash"], compatible_manifest["execution_plan_hash"]);
        let reverse_error = crate::manifest::reconcile_output_run_resume(
            &run_directory.join("parts"),
            &compatible_manifest.to_string(),
            &legacy_manifest,
            &std::collections::BTreeMap::new(),
        )
        .expect_err("a legacy plan must reject current results before inspecting parts");
        assert!(reverse_error.to_string().contains(expected_mismatch), "unexpected error: {reverse_error}");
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
                for format in [g_plan::GpuGenotypeFormat::Packed8, g_plan::GpuGenotypeFormat::Dosage] {
                    assert_legacy_policy_rejected_before_mutation(
                        association_mode,
                        correction_method,
                        format,
                        "/execution_plan",
                        policy_name,
                    );
                }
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
fn every_output_rejects_legacy_or_incompatible_statistic_types_before_mutation() {
    for (mode, method) in [
        (g_plan::AssociationMode::Regenie2Linear, g_plan::BinaryFallbackMethod::ScoreOnly),
        (g_plan::AssociationMode::Regenie2Binary, g_plan::BinaryFallbackMethod::ScoreOnly),
        (g_plan::AssociationMode::Regenie2Binary, g_plan::BinaryFallbackMethod::FirthApproximate),
    ] {
        for format in [g_plan::GpuGenotypeFormat::Packed8, g_plan::GpuGenotypeFormat::Dosage] {
            assert_legacy_policy_rejected_before_mutation(
                mode,
                method,
                format,
                "/execution_plan/output_writer",
                "result_statistic_dtypes",
            );
        }
    }
}

#[test]
fn approximate_firth_rejects_legacy_sparsity_and_selection_policies() {
    for policy in ["approximate_firth_sparsity_policy", "binary_firth_selection_policy"] {
        assert_legacy_policy_rejected_before_mutation(
            g_plan::AssociationMode::Regenie2Binary,
            g_plan::BinaryFallbackMethod::FirthApproximate,
            g_plan::GpuGenotypeFormat::Packed8,
            "/execution_plan/jax_policy",
            policy,
        );
    }
}

#[test]
fn approximate_firth_rejects_missing_or_mismatched_projection_policy() {
    for format in [g_plan::GpuGenotypeFormat::Packed8, g_plan::GpuGenotypeFormat::Dosage] {
        assert_legacy_policy_rejected_before_mutation(
            g_plan::AssociationMode::Regenie2Binary,
            g_plan::BinaryFallbackMethod::FirthApproximate,
            format,
            "/execution_plan/jax_policy",
            "binary_firth_projection_policy",
        );
    }
}

#[test]
fn packed8_firth_rejects_missing_or_mismatched_orientation_policy() {
    assert_legacy_policy_rejected_before_mutation(
        g_plan::AssociationMode::Regenie2Binary,
        g_plan::BinaryFallbackMethod::FirthApproximate,
        g_plan::GpuGenotypeFormat::Packed8,
        "/execution_plan/jax_policy",
        "binary_firth_packed8_policy",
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
            for format in [g_plan::GpuGenotypeFormat::Packed8, g_plan::GpuGenotypeFormat::Dosage] {
                assert_legacy_policy_rejected_before_mutation(
                    g_plan::AssociationMode::Regenie2Binary,
                    correction_method,
                    format,
                    "/execution_plan/jax_policy",
                    policy_name,
                );
            }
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
                assert!(writer.get("result_statistic_dtype").is_none());
                assert_eq!(
                    writer["result_statistic_dtypes"],
                    serde_json::json!({
                        "BETA": "float32", "SE": "float32", "CHISQ": "float64", "LOG10P": "float64",
                    })
                );
                let policies = &manifest["execution_plan"]["jax_policy"];
                let binary_mode = association_mode == g_plan::AssociationMode::Regenie2Binary;
                let firth = binary_mode && correction_method == g_plan::BinaryFallbackMethod::FirthApproximate;
                assert_eq!(
                    policies.get("binary_covariate_policy"),
                    binary_mode.then_some(&serde_json::json!("centered_scaled_qr_exact_binary_scales_v4")),
                );
                assert_eq!(
                    policies.get("binary_score_validity_policy"),
                    binary_mode.then_some(&serde_json::json!("weighted_qr_float64_integer_accumulation_v4")),
                );
                assert_eq!(
                    policies.get("binary_firth_selection_policy"),
                    firth.then_some(&serde_json::json!("strict_float64_log10p_v1")),
                );
                assert_eq!(
                    policies.get("binary_firth_projection_policy"),
                    firth.then_some(&serde_json::json!("weighted_residual_float64_v1")),
                );
                assert_eq!(
                    policies.get("binary_firth_packed8_policy"),
                    (firth && format == g_plan::GpuGenotypeFormat::Packed8)
                        .then_some(&serde_json::json!("orient_numerator_before_float32_v1")),
                );
                let linear = policies.get("linear_dosage_precision_policy");
                let binary = policies.get("binary_dosage_precision_policy");
                match (association_mode, format) {
                    (g_plan::AssociationMode::Regenie2Linear, g_plan::GpuGenotypeFormat::Dosage) => {
                        assert_eq!(linear, Some(&serde_json::json!("oriented_float64_above_8_bits_v1")));
                        assert!(binary.is_none());
                    }
                    (g_plan::AssociationMode::Regenie2Binary, g_plan::GpuGenotypeFormat::Dosage) => {
                        assert!(linear.is_none());
                        assert_eq!(binary, Some(&serde_json::json!("oriented_before_rounding_all_widths_v2")));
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

#[test]
fn plan_hash_preserves_inactive_linear_threshold_and_distinguishes_adjacent_binary_thresholds() {
    let directory = TestDirectory::new("threshold-precision");
    let phenotype_names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &phenotype_names);
    let mut fingerprint_cache = crate::manifest::ManifestFileFingerprintCache::default();
    let mut build = |mode, method, threshold: f64| {
        let mut plan = run_plan(&directory, &inputs, &phenotype_names, false, 1);
        let plan = Arc::get_mut(&mut plan).expect("test plan has one owner");
        plan.association_mode = mode;
        plan.correction.method = method;
        plan.correction.p_threshold = g_plan::Probability::try_from(threshold).expect("valid test threshold");
        let manifest = crate::manifest::build_current_run_manifest_header_value_with_cache(
            plan,
            &header(PRIMARY_PHENOTYPE, &inputs, 1),
            &mut fingerprint_cache,
        )
        .expect("manifest header builds");
        let serialized = serde_json::to_vec(&manifest).expect("manifest serializes");
        let parsed: Value = serde_json::from_slice(&serialized).expect("manifest parses");
        let execution_plan = &parsed["execution_plan"];
        let expected = match mode {
            g_plan::AssociationMode::Regenie2Linear => f64::from(0.05_f32),
            g_plan::AssociationMode::Regenie2Binary => threshold,
        };
        let stored = execution_plan["binary_correction_plan"]["p_threshold"].as_f64().expect("threshold is numeric");
        assert_eq!(stored.to_bits(), expected.to_bits());
        let hash = crate::manifest::build_manifest_value_sha256(execution_plan).expect("parsed plan hashes");
        assert_eq!(parsed["execution_plan_hash"], hash);
        hash
    };
    let linear = g_plan::AssociationMode::Regenie2Linear;
    let score = g_plan::BinaryFallbackMethod::ScoreOnly;
    assert_eq!(build(linear, score, 0.05), build(linear, score, 0.05_f64.next_up()));
    for method in [score, g_plan::BinaryFallbackMethod::FirthApproximate] {
        let binary = g_plan::AssociationMode::Regenie2Binary;
        for threshold in [0.05_f64, 5.0e-8] {
            assert_ne!(build(binary, method, threshold), build(binary, method, threshold.next_up()));
        }
    }
}
