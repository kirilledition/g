use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::error::OutputError;

use super::{
    ManifestFileFingerprintCache, RESUME_POLICY, RUN_MANIFEST_SCHEMA_VERSION, build_manifest_value_sha256,
    manifest_file_fingerprint_to_value,
};

pub struct CurrentRunManifestHeaderInput {
    pub phenotype_name: String,
    pub bgen_source_identity: Arc<g_genotype_contracts::BgenSourceIdentity>,
    pub covariate_names: Arc<[String]>,
    pub prediction_loco_files: Arc<[PredictionLocoFileFingerprint]>,
    pub sample_count: usize,
    pub variant_count: usize,
    pub resolved_gpu_genotype_format: g_plan::GpuGenotypeFormat,
    pub sample_mode: g_plan::MultiPhenotypeSampleMode,
    pub phenotype_compute_group_id: Arc<str>,
    pub sample_set_fingerprint: Arc<str>,
    /// Ordered BGEN sample union used for joint INFO filtering, when enabled.
    pub info_union_fingerprint: Option<Arc<str>>,
    pub covariate_design_fingerprint: Arc<str>,
    pub phenotype_design_fingerprint: Arc<str>,
    pub prediction_alignment_fingerprint: Arc<str>,
}

#[derive(Clone)]
pub struct PredictionLocoFileFingerprint {
    pub(crate) phenotype_name: Arc<str>,
    pub(crate) file_fingerprint: Arc<super::ManifestFileFingerprint>,
}

// Keeping the canonical manifest value in one function makes the exact hashed
// field set and its serialization order reviewable as one compatibility unit.
#[allow(clippy::too_many_lines)]
pub(crate) fn build_current_run_manifest_header_value_with_cache(
    run_plan: &g_plan::RunPlan,
    input: &CurrentRunManifestHeaderInput,
    fingerprint_cache: &mut ManifestFileFingerprintCache,
) -> Result<Value, OutputError> {
    let bgen_fingerprint = bgen_source_identity_to_value(&input.bgen_source_identity);
    let sample_fingerprint = build_optional_file_fingerprint_with_cache(
        fingerprint_cache,
        Some(Path::new(&run_plan.input.sample_path)),
        true,
    )?;
    let phenotype_file_fingerprint = build_required_file_fingerprint_with_cache(
        fingerprint_cache,
        Path::new(&run_plan.input.phenotype_path),
        true,
        "phenotype file",
    )?;
    let covariate_file_fingerprint = build_optional_file_fingerprint_with_cache(
        fingerprint_cache,
        run_plan.input.covariate_path.as_deref().map(Path::new),
        true,
    )?;
    let prediction_list_fingerprint = build_required_file_fingerprint_with_cache(
        fingerprint_cache,
        Path::new(&run_plan.input.prediction_list_path),
        true,
        "prediction list",
    )?;
    let prediction_loco_files = prediction_loco_file_fingerprints_to_value(&input.prediction_loco_files)?;
    let prediction_inputs = json!({
        "prediction_list": prediction_list_fingerprint,
        "loco_files": prediction_loco_files,
    });
    let binary_correction_plan = json!({
        "method": run_plan.correction.method.as_str(),
        "p_threshold": run_plan.correction.p_threshold.get(),
        "firth_se": run_plan.correction.firth_se,
    });
    let binary_kernel_config = match run_plan.association_mode {
        g_plan::AssociationMode::Regenie2Binary => {
            serde_json::to_value(&run_plan.compute.kernels).map_err(OutputError::runtime)?
        }
        g_plan::AssociationMode::Regenie2Linear => Value::Null,
    };
    let association_backend = json!({
        "kind": input.resolved_gpu_genotype_format.association_backend_kind(),
        "genotype_format": input.resolved_gpu_genotype_format.as_str(),
    });
    let output_mode = crate::schema::OutputMode::from_run_plan(run_plan);
    let approximate_firth_pseudo_inner_policy =
        (output_mode == crate::schema::OutputMode::BinaryFirth).then_some("float32_elementwise_float64_reduction");
    let mut jax_policy = json!({
        "device": run_plan.compute.device.as_str(),
        "enable_x64": true,
        "matmul_precision": "float32",
        "approximate_firth_pseudo_inner_policy": approximate_firth_pseudo_inner_policy,
    });
    match run_plan.association_mode {
        g_plan::AssociationMode::Regenie2Linear => {
            jax_policy["linear_loco_policy"] = json!("scaled_prediction_full_null_variance_v1");
            jax_policy["linear_projection_policy"] = json!("centered_scaled_float64_qr_explicit_residual_v1");
            jax_policy["linear_residual_resolution"] = json!("relative_float64_dimension_epsilon_v1");
            // A different CUDA projection height can change the FP64 reduction order.
            jax_policy["linear_reduction_policy"] = json!(match run_plan.compute.device {
                g_plan::Device::Cpu => "independent_trait_reductions_v2",
                g_plan::Device::Gpu => "independent_trait_reductions_cuda4_v3",
            });
            jax_policy["linear_variance_policy"] = json!("explicit_residual_constant_intercept_v3");
            jax_policy["linear_score_status_policy"] = json!("invalid_score_failed_f64_v1");
            jax_policy["linear_tail_policy"] = json!("uniform_chisq_logtaileval_v2");
        }
        g_plan::AssociationMode::Regenie2Binary => {
            jax_policy["binary_null_logistic_policy"] = json!("float64_centered_loco_safeguarded_newton_v1");
            jax_policy["binary_covariate_policy"] = json!("centered_scaled_float64_qr_to_float32_v1");
            jax_policy["binary_score_validity_policy"] = json!("reject_uniform_dosages_v1");
        }
    }
    if approximate_firth_pseudo_inner_policy.is_some() {
        jax_policy["null_firth_initial_convergence_policy"] = json!("finite_initial_state_converged_score_v1");
        jax_policy["approximate_firth_sparse_dispatch_policy"] = json!("exact_observed_mac_imputed_nonzeros_v2");
        jax_policy["approximate_firth_projection_policy"] = json!("weighted_residuals_float64_v1");
        jax_policy["approximate_firth_pseudo_iteration_policy"] = json!("dense_cap_sparse_half_v1");
        if matches!(
            input.resolved_gpu_genotype_format,
            g_plan::GpuGenotypeFormat::Packed8 | g_plan::GpuGenotypeFormat::Mixed
        ) {
            jax_policy["binary_firth_packed8_policy"] = json!("orient_numerator_before_float32_v1");
        }
    }
    let output_schema = crate::schema::OutputSchema::for_mode(output_mode);
    let score_dtype = match run_plan.association_mode {
        g_plan::AssociationMode::Regenie2Linear => "float64",
        g_plan::AssociationMode::Regenie2Binary => "float32",
    };
    let output_writer = json!({
        "writer_thread_count": run_plan.output.writer_thread_count,
        "writer_queue_depth": crate::WRITER_QUEUE_DEPTH,
        "chunks_per_parquet_file": crate::CHUNKS_PER_PARQUET_FILE,
        "parquet_compression": "zstd",
        "parquet_writer_version": crate::writer::REGENIE_STEP2_PARQUET_WRITER_VERSION.as_num(),
        "parquet_write_batch_size": crate::writer::REGENIE_STEP2_PARQUET_WRITE_BATCH_SIZE,
        "parquet_max_row_group_size": crate::writer::REGENIE_STEP2_PARQUET_MAX_ROW_GROUP_SIZE,
        "parquet_float_column_encoding": crate::writer::REGENIE_STEP2_PARQUET_FLOAT_ENCODING.to_string(),
        "result_statistic_dtype": output_schema.statistic_dtype,
        "parquet_part_binding": "execution_plan_hash_v1",
    });
    let sample_count = i64::try_from(input.sample_count)
        .map_err(|_| OutputError::InvalidInput("Sample count does not fit manifest int64.".to_string()))?;
    let variant_count = i64::try_from(input.variant_count)
        .map_err(|_| OutputError::InvalidInput("Variant count does not fit manifest int64.".to_string()))?;
    let mut execution_plan = json!({
        "association_mode": run_plan.association_mode.as_str(),
        "association_backend": association_backend,
        "bgen": bgen_fingerprint,
        "sample": sample_fingerprint,
        "phenotype_file": phenotype_file_fingerprint,
        "phenotype_name": input.phenotype_name,
        "covariate_file": covariate_file_fingerprint,
        "covariate_names": input.covariate_names.as_ref(),
        "prediction_inputs": prediction_inputs,
        "sample_count": sample_count,
        "variant_count": variant_count,
        "chunk_size": run_plan.chunk_size,
        "binary_correction_plan": binary_correction_plan,
        "binary_kernel_config": binary_kernel_config,
        "jax_policy": jax_policy,
        "score_dtype": score_dtype,
        "genotype_summary_policy": output_schema.genotype_summary_policy,
        "multi_phenotype_sample_mode": input.sample_mode.as_str(),
        "phenotype_compute_group_id": input.phenotype_compute_group_id.as_ref(),
        "sample_set_fingerprint": input.sample_set_fingerprint.as_ref(),
        "covariate_design_fingerprint": input.covariate_design_fingerprint.as_ref(),
        "phenotype_design_fingerprint": input.phenotype_design_fingerprint.as_ref(),
        "prediction_alignment_fingerprint": input.prediction_alignment_fingerprint.as_ref(),
        "output_writer": output_writer,
        "resume_policy": RESUME_POLICY,
    });
    if run_plan.association_mode == g_plan::AssociationMode::Regenie2Linear {
        execution_plan["linear_kernel_config"] =
            serde_json::to_value(run_plan.compute.kernels.linear).map_err(OutputError::runtime)?;
    }
    if let Some(minimum_info) = run_plan.input.minimum_info {
        execution_plan["info_filter"] =
            info_filter_value(minimum_info, run_plan.input.info_scope, input.info_union_fingerprint.as_deref())?;
    }
    let execution_plan_hash = build_manifest_value_sha256(&execution_plan)?;
    let current_header = json!({
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "output_schema_version": output_schema.version,
        "execution_plan": execution_plan,
        "execution_plan_hash": execution_plan_hash,
    });
    Ok(current_header)
}

fn info_filter_value(
    minimum_info: f64,
    scope: g_plan::InfoScope,
    union_fingerprint: Option<&str>,
) -> Result<Value, OutputError> {
    g_plan::MinimumInfo::try_from(minimum_info)
        .map_err(|error| OutputError::InvalidInput(format!("Minimum INFO {error}.")))?;
    // Preserve the exact comparison boundary across JSON parsers and round trips.
    let mut policy = json!({
        "policy": "bgen_posterior_float64_v1",
        "minimum_info": minimum_info.to_string(),
        "minimum_info_bits": format!("{:016x}", minimum_info.to_bits()),
        "scope": scope.as_str(),
    });
    if scope == g_plan::InfoScope::Joint {
        let fingerprint = union_fingerprint.filter(|value| !value.trim().is_empty()).ok_or_else(|| {
            OutputError::InvalidInput("Joint INFO filtering requires a sample union fingerprint.".to_string())
        })?;
        policy["union_fingerprint"] = json!(fingerprint);
    }
    Ok(policy)
}

pub(crate) fn info_filter_plan_hash(current_header: &Value) -> Result<Option<&str>, OutputError> {
    if current_header.pointer("/execution_plan/info_filter").is_none() {
        return Ok(None);
    }
    current_header
        .get("execution_plan_hash")
        .and_then(Value::as_str)
        .filter(|hash| !hash.is_empty())
        .map(Some)
        .ok_or_else(|| OutputError::InvalidInput("Filtered output requires an execution plan hash.".to_string()))
}

fn bgen_source_identity_to_value(identity: &g_genotype_contracts::BgenSourceIdentity) -> Value {
    let resolved_path = identity.canonical_path.as_ref().unwrap_or(&identity.configured_path);
    json!({
        "path": resolved_path.display().to_string(),
        "configured_path": identity.configured_path.display().to_string(),
        "size": identity.file_size,
        "mtime_ns": identity.modification_time_nanoseconds,
        "ctime_ns": identity.change_time_nanoseconds,
        "device": identity.device_identifier,
        "inode": identity.inode_identifier,
        "content_hash_algorithm": "opened-file-identity",
        "content_sha256": Value::Null,
    })
}

fn prediction_loco_file_fingerprints_to_value(
    fingerprints: &[PredictionLocoFileFingerprint],
) -> Result<Value, OutputError> {
    let values = fingerprints
        .iter()
        .map(|fingerprint| {
            let content_sha256 = fingerprint.file_fingerprint.content_sha256.as_deref().ok_or_else(|| {
                OutputError::Runtime("LOCO prediction file fingerprint must include a content hash.".to_string())
            })?;
            Ok(json!({
                "phenotype": fingerprint.phenotype_name.as_ref(),
                "path": &fingerprint.file_fingerprint.path,
                "size": fingerprint.file_fingerprint.size,
                "mtime_ns": fingerprint.file_fingerprint.mtime_ns,
                "content_hash_algorithm": &fingerprint.file_fingerprint.content_hash_algorithm,
                "content_sha256": content_sha256,
            }))
        })
        .collect::<Result<Vec<_>, OutputError>>()?;
    Ok(Value::Array(values))
}

fn build_required_file_fingerprint_with_cache(
    fingerprint_cache: &mut ManifestFileFingerprintCache,
    path: &Path,
    include_content_hash: bool,
    role_name: &str,
) -> Result<Value, OutputError> {
    build_optional_file_fingerprint_with_cache(fingerprint_cache, Some(path), include_content_hash)?
        .ok_or_else(|| OutputError::InvalidInput(format!("{role_name} fingerprint is required.")))
}

fn build_optional_file_fingerprint_with_cache(
    fingerprint_cache: &mut ManifestFileFingerprintCache,
    path: Option<&Path>,
    include_content_hash: bool,
) -> Result<Option<Value>, OutputError> {
    let Some(file_path) = path else {
        return Ok(None);
    };
    fingerprint_cache
        .build_file_fingerprint(file_path, include_content_hash)
        .map(|fingerprint| Some(manifest_file_fingerprint_to_value(fingerprint.as_ref())))
}

#[cfg(test)]
mod tests {
    use g_plan::InfoScope;
    use serde_json::json;

    use super::{build_manifest_value_sha256, info_filter_plan_hash, info_filter_value};

    #[test]
    fn joint_info_policy_identifies_the_exact_threshold_scope_and_sample_union() {
        let cutoff = 0.8_f64;
        let joint = info_filter_value(cutoff, InfoScope::Joint, Some("first")).expect("joint policy");
        assert_eq!(
            joint,
            json!({
                "policy": "bgen_posterior_float64_v1",
                "minimum_info": "0.8",
                "minimum_info_bits": "3fe999999999999a",
                "scope": "joint",
                "union_fingerprint": "first"
            })
        );
        let individual = info_filter_value(cutoff, InfoScope::PerPhenotype, Some("first")).expect("separate policy");
        assert_eq!(individual["scope"], "per-phenotype");
        assert_eq!(individual, info_filter_value(cutoff, InfoScope::PerPhenotype, None).expect("unused union"));
        let joint_hash = build_manifest_value_sha256(&joint).expect("joint hash");
        for changed in [
            info_filter_value(cutoff, InfoScope::Joint, Some("second")).expect("different union"),
            info_filter_value(cutoff.next_up(), InfoScope::Joint, Some("first")).expect("next threshold"),
            individual,
        ] {
            assert_ne!(joint_hash, build_manifest_value_sha256(&changed).expect("changed hash"));
        }
    }

    #[test]
    fn info_policy_requires_valid_inputs_and_a_hash_only_when_enabled() {
        for fingerprint in [None, Some(""), Some(" ")] {
            info_filter_value(0.0, InfoScope::Joint, fingerprint).expect_err("missing union");
        }
        for cutoff in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
            info_filter_value(cutoff, InfoScope::PerPhenotype, None).expect_err("invalid threshold");
        }
        let mut header = json!({"execution_plan": {}, "execution_plan_hash": "hash"});
        assert_eq!(info_filter_plan_hash(&header).expect("unfiltered"), None);
        header["execution_plan"]["info_filter"] =
            info_filter_value(0.0, InfoScope::Joint, Some("first")).expect("zero is an active threshold");
        assert_eq!(info_filter_plan_hash(&header).expect("filtered"), Some("hash"));
        header["execution_plan_hash"] = json!(null);
        info_filter_plan_hash(&header).expect_err("absent plan hash");
    }
}
