use std::sync::Arc;

use serde_json::Value;

use super::{
    PRIMARY_PHENOTYPE, TestDirectory, header, initialize_manager, planned_run_directories, read_manifest, run_plan,
    single_chunk_plan, test_inputs,
};
use crate::OutputManager;

fn assert_legacy_policy_rejected_before_mutation(
    association_mode: g_plan::AssociationMode,
    correction_method: g_plan::BinaryFallbackMethod,
    policy_parent: &str,
    policy_name: &str,
) {
    assert_legacy_policy_rejected_for_format(
        association_mode,
        correction_method,
        g_plan::GpuGenotypeFormat::Packed8,
        policy_parent,
        policy_name,
    );
}

fn assert_legacy_policy_rejected_for_format(
    association_mode: g_plan::AssociationMode,
    correction_method: g_plan::BinaryFallbackMethod,
    genotype_format: g_plan::GpuGenotypeFormat,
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
    let make_header = || {
        let mut input = header(PRIMARY_PHENOTYPE, &inputs, 1);
        input.resolved_gpu_genotype_format = genotype_format;
        input
    };
    let mut manager = OutputManager::open(initial_plan, "# test configuration\n".to_string()).expect("manager opens");
    manager.initialize(vec![make_header()], &single_chunk_plan(0..1), false).expect("manager initializes");
    manager.abort().expect("initial manager closes");
    let manifest_path = run_directory.join("run_manifest.json");
    let config_path = run_directory.join("effective_config.toml");
    let original_config_bytes = std::fs::read(&config_path).expect("configuration is readable");
    let compatible_manifest = read_manifest(&run_directory);
    let previous_policy = match (policy_name, association_mode) {
        ("genotype_summary_policy", g_plan::AssociationMode::Regenie2Linear) => "float64_moments_v1",
        ("genotype_summary_policy", g_plan::AssociationMode::Regenie2Binary) => {
            "float64_moments_until_float32_boundary_v1"
        }
        ("approximate_firth_sparse_dispatch_policy", _) => "revalidate_after_orientation_v1",
        ("linear_variance_policy", _) => "explicit_residual_near_cutoff_v2",
        _ => "previous_numerical_policy",
    };
    for replacement in [None, Some(previous_policy)] {
        let mut legacy_manifest = compatible_manifest.clone();
        let policies = legacy_manifest
            .pointer_mut(policy_parent)
            .and_then(Value::as_object_mut)
            .expect("policy parent is an object");
        policies.remove(policy_name).expect("new manifests fingerprint the numerical policy");
        if let Some(replacement) = replacement {
            policies.insert(policy_name.to_string(), Value::String(replacement.to_string()));
        }
        legacy_manifest["execution_plan_hash"] = Value::String(
            crate::manifest::build_manifest_value_sha256(&legacy_manifest["execution_plan"])
                .expect("legacy execution plan hashes"),
        );
        assert_ne!(legacy_manifest["execution_plan_hash"], compatible_manifest["execution_plan_hash"]);
        let legacy_manifest_bytes = serde_json::to_vec_pretty(&legacy_manifest).expect("legacy manifest serializes");
        std::fs::write(&manifest_path, &legacy_manifest_bytes).expect("legacy manifest is written");
        let mut resume_plan = run_plan(&directory, &inputs, &phenotype_names, true, 1);
        let resume_plan_value = Arc::get_mut(&mut resume_plan).expect("test plan has one owner");
        resume_plan_value.association_mode = association_mode;
        resume_plan_value.correction.method = correction_method;
        let mut resume_manager = OutputManager::open(resume_plan, "# changed numerical policy\n".to_string())
            .expect("legacy manager opens before compatibility validation");
        let error = resume_manager
            .initialize(vec![make_header()], &single_chunk_plan(0..1), false)
            .expect_err("missing or mismatched numerical policy rejects legacy resume");
        assert!(error.to_string().contains(policy_name), "unexpected error: {error}");
        drop(resume_manager);
        assert_eq!(std::fs::read(&manifest_path).expect("manifest remains readable"), legacy_manifest_bytes);
        assert_eq!(std::fs::read(&config_path).expect("configuration remains readable"), original_config_bytes);
    }
}

#[test]
fn every_association_mode_rejects_legacy_genotype_summary_policy() {
    for association_mode in [g_plan::AssociationMode::Regenie2Linear, g_plan::AssociationMode::Regenie2Binary] {
        for correction_method in
            [g_plan::BinaryFallbackMethod::ScoreOnly, g_plan::BinaryFallbackMethod::FirthApproximate]
        {
            assert_legacy_policy_rejected_before_mutation(
                association_mode,
                correction_method,
                "/execution_plan",
                "genotype_summary_policy",
            );
        }
    }
}

#[test]
fn linear_resume_rejects_legacy_projection_policy() {
    for policy_name in ["linear_projection_policy", "linear_residual_resolution", "linear_loco_policy"] {
        assert_legacy_policy_rejected_before_mutation(
            g_plan::AssociationMode::Regenie2Linear,
            g_plan::BinaryFallbackMethod::ScoreOnly,
            "/execution_plan/jax_policy",
            policy_name,
        );
    }
}

#[test]
fn linear_resume_requires_reduction_variance_and_tail_policies() {
    for policy_name in
        ["linear_reduction_policy", "linear_variance_policy", "linear_tail_policy", "linear_score_status_policy"]
    {
        assert_legacy_policy_rejected_before_mutation(
            g_plan::AssociationMode::Regenie2Linear,
            g_plan::BinaryFallbackMethod::ScoreOnly,
            "/execution_plan/jax_policy",
            policy_name,
        );
    }
}

#[test]
fn approximate_firth_resume_requires_dispatch_and_projection_policies() {
    for policy_name in ["approximate_firth_sparse_dispatch_policy", "approximate_firth_projection_policy"] {
        assert_legacy_policy_rejected_before_mutation(
            g_plan::AssociationMode::Regenie2Binary,
            g_plan::BinaryFallbackMethod::FirthApproximate,
            "/execution_plan/jax_policy",
            policy_name,
        );
    }
}

#[test]
fn approximate_firth_resume_requires_current_pseudo_iteration_policy_for_every_format() {
    for format in
        [g_plan::GpuGenotypeFormat::Dosage, g_plan::GpuGenotypeFormat::Packed8, g_plan::GpuGenotypeFormat::Mixed]
    {
        assert_legacy_policy_rejected_for_format(
            g_plan::AssociationMode::Regenie2Binary,
            g_plan::BinaryFallbackMethod::FirthApproximate,
            format,
            "/execution_plan/jax_policy",
            "approximate_firth_pseudo_iteration_policy",
        );
    }
}

#[test]
fn packed8_firth_resume_rejects_legacy_orientation_in_packed_and_mixed_plans() {
    for format in [g_plan::GpuGenotypeFormat::Packed8, g_plan::GpuGenotypeFormat::Mixed] {
        assert_legacy_policy_rejected_for_format(
            g_plan::AssociationMode::Regenie2Binary,
            g_plan::BinaryFallbackMethod::FirthApproximate,
            format,
            "/execution_plan/jax_policy",
            "binary_firth_packed8_policy",
        );
    }
}

#[test]
fn packed8_firth_policy_is_absent_when_the_kernel_cannot_run() {
    for (association_mode, correction_method, format) in [
        (
            g_plan::AssociationMode::Regenie2Linear,
            g_plan::BinaryFallbackMethod::FirthApproximate,
            g_plan::GpuGenotypeFormat::Mixed,
        ),
        (
            g_plan::AssociationMode::Regenie2Binary,
            g_plan::BinaryFallbackMethod::ScoreOnly,
            g_plan::GpuGenotypeFormat::Packed8,
        ),
        (
            g_plan::AssociationMode::Regenie2Binary,
            g_plan::BinaryFallbackMethod::FirthApproximate,
            g_plan::GpuGenotypeFormat::Dosage,
        ),
    ] {
        let directory = TestDirectory::new("no-packed8-firth");
        let names = [PRIMARY_PHENOTYPE];
        let inputs = test_inputs(&directory, &names);
        let mut plan = run_plan(&directory, &inputs, &names, false, 1);
        let settings = Arc::get_mut(&mut plan).expect("plan has one owner");
        settings.association_mode = association_mode;
        settings.correction.method = correction_method;
        let run_directory = planned_run_directories(&plan).remove(0);
        let mut input = header(PRIMARY_PHENOTYPE, &inputs, 1);
        input.resolved_gpu_genotype_format = format;
        let mut manager = OutputManager::open(plan, "# test configuration\n".to_string()).expect("manager opens");
        manager.initialize(vec![input], &single_chunk_plan(0..1), false).expect("manager initializes");
        manager.abort().expect("manager closes");
        let manifest = read_manifest(&run_directory);
        let policies = &manifest["execution_plan"]["jax_policy"];
        assert!(policies.get("binary_firth_packed8_policy").is_none());
        if association_mode == g_plan::AssociationMode::Regenie2Binary
            && correction_method == g_plan::BinaryFallbackMethod::FirthApproximate
        {
            assert_eq!(policies["approximate_firth_pseudo_iteration_policy"], "dense_cap_sparse_half_v1");
        } else {
            assert!(policies.get("approximate_firth_pseudo_iteration_policy").is_none());
        }
    }
}

#[test]
fn resume_requires_current_compute_and_output_precision() {
    for (policy_parent, policy_name) in
        [("/execution_plan", "score_dtype"), ("/execution_plan/output_writer", "result_statistic_dtype")]
    {
        for (association_mode, correction_method) in [
            (g_plan::AssociationMode::Regenie2Linear, g_plan::BinaryFallbackMethod::ScoreOnly),
            (g_plan::AssociationMode::Regenie2Binary, g_plan::BinaryFallbackMethod::ScoreOnly),
            (g_plan::AssociationMode::Regenie2Binary, g_plan::BinaryFallbackMethod::FirthApproximate),
        ] {
            assert_legacy_policy_rejected_before_mutation(
                association_mode,
                correction_method,
                policy_parent,
                policy_name,
            );
        }
    }
}

#[test]
fn score_only_rejects_unbound_parquet_part_policy() {
    assert_legacy_policy_rejected_before_mutation(
        g_plan::AssociationMode::Regenie2Binary,
        g_plan::BinaryFallbackMethod::ScoreOnly,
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
                "/execution_plan/jax_policy",
                policy_name,
            );
        }
    }
}

#[test]
fn resume_refreshes_descriptive_metadata_without_changing_the_execution_plan() {
    let directory = TestDirectory::new("resume-metadata");
    let phenotype_names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &phenotype_names);
    let initial_plan = run_plan(&directory, &inputs, &phenotype_names, false, 1);
    let run_directory = planned_run_directories(&initial_plan).remove(0);
    let planned_ranges = single_chunk_plan(0..1);
    let manager = initialize_manager(initial_plan, &inputs, &phenotype_names, &planned_ranges);
    manager.finish_interrupted("SIGTERM").expect("interrupted manifest is saved");
    let mut previous = read_manifest(&run_directory);
    let original_command = previous["command"].clone();
    previous["command"]["effective_config"] = Value::from("former/location.toml");
    std::fs::write(
        run_directory.join("run_manifest.json"),
        serde_json::to_vec(&previous).expect("manifest serializes"),
    )
    .expect("previous command is recorded");

    let mut resume_plan = run_plan(&directory, &inputs, &phenotype_names, true, 1);
    Arc::get_mut(&mut resume_plan).expect("test plan has one owner").compute.cpu_thread_count = Some(2);
    let resumed = initialize_manager(resume_plan, &inputs, &phenotype_names, &planned_ranges);
    let running = read_manifest(&run_directory);
    assert_eq!(running["status"], "running");
    assert_eq!(
        running["execution_plan"]["jax_policy"]["approximate_firth_pseudo_iteration_policy"],
        "dense_cap_sparse_half_v1"
    );
    assert!(running.get("interrupted_signal").is_none());
    assert_eq!(running["command"], original_command);
    assert_eq!(running["runtime"]["cpu_threads"], 2);
    assert_eq!(running["execution_plan_hash"], previous["execution_plan_hash"]);
    resumed.abort().expect("resumed manager closes");
}
