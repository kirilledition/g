use std::collections::BTreeSet;

use g_plan as plan;

use super::resolved::RegenieConfigData;
use super::{ConfigError, ConfigResult};

/// Validate a resolved runtime config before execution.
///
/// # Errors
///
/// Returns an error when required inputs are missing or options conflict semantically.
pub(crate) fn validate_config(config: &RegenieConfigData) -> ConfigResult<()> {
    validate_required_input_config(config)?;
    validate_compute_config(config)?;
    validate_binary_config(config)?;
    Ok(())
}

fn validate_required_input_config(config: &RegenieConfigData) -> ConfigResult<()> {
    if config.input.bgen.is_none() {
        return Err(ConfigError::new("Exactly one genotype source is required; currently only --bgen is supported."));
    }
    if config.input.sample.is_none() {
        return Err(ConfigError::new("--sample is required; BGEN inputs must be paired with an Oxford sample file."));
    }
    if config.input.pheno_file.is_none() {
        return Err(ConfigError::new("--phenoFile is required."));
    }
    if config.input.pheno_columns.is_empty() {
        return Err(ConfigError::new("At least one --phenoCol entry is required."));
    }
    validate_data_column_names(&config.input.pheno_columns, "phenotype")?;
    validate_data_column_names(&config.input.covar_columns, "covariate")?;
    if config.input.covar_file.is_some() && config.input.covar_columns.is_empty() {
        return Err(ConfigError::new(
            "--covarFile requires at least one --covarCol (input.covar_columns). Omit both for intercept-only runs.",
        ));
    }
    if config.input.covar_file.is_none() && !config.input.covar_columns.is_empty() {
        return Err(ConfigError::new("--covarCol requires --covarFile (input.covar_file)."));
    }
    if config.input.pred.is_none() {
        return Err(ConfigError::new("--pred is required for REGENIE Step 2."));
    }
    if config.g_output.out.is_none() {
        return Err(ConfigError::new("--out is required."));
    }
    Ok(())
}

fn validate_compute_config(config: &RegenieConfigData) -> ConfigResult<()> {
    validate_quantitative_binary_config(config)?;
    Ok(())
}

fn validate_binary_config(config: &RegenieConfigData) -> ConfigResult<()> {
    if config.provenance.p_threshold && config.binary.fallback_method == plan::BinaryFallbackMethod::ScoreOnly {
        return Err(ConfigError::new("--pThresh (binary.p_threshold) requires --binary-fallback=firth_approximate."));
    }
    if config.binary.firth_se && config.binary.fallback_method != plan::BinaryFallbackMethod::FirthApproximate {
        return Err(ConfigError::new("--firth-se requires --binary-fallback=firth_approximate."));
    }
    Ok(())
}

fn validate_data_column_names(names: &[String], kind: &str) -> ConfigResult<()> {
    let mut seen_names = BTreeSet::new();
    let mut duplicate_names = BTreeSet::new();
    for name in names {
        if matches!(name.as_str(), "FID" | "IID") {
            return Err(ConfigError::new(format!("Sample identifier '{name}' cannot be selected as a {kind}.")));
        }
        if !seen_names.insert(name) {
            duplicate_names.insert(name.as_str());
        }
    }
    if duplicate_names.is_empty() {
        return Ok(());
    }
    let duplicate_summary = duplicate_names.into_iter().collect::<Vec<_>>().join(", ");
    Err(ConfigError::new(format!("Duplicate {kind} names are not allowed: {duplicate_summary}.")))
}

fn validate_quantitative_binary_config(config: &RegenieConfigData) -> ConfigResult<()> {
    if config.trait_config.trait_type != plan::RegenieTraitType::Quantitative {
        return Ok(());
    }
    let mut binary_only_option_names = Vec::new();
    if config.provenance.fallback_method {
        binary_only_option_names.push("binary-fallback");
    }
    if config.provenance.firth_se {
        binary_only_option_names.push("firth-se");
    }
    if config.provenance.p_threshold {
        binary_only_option_names.push("pThresh");
    }
    raise_for_quantitative_binary_only_options(&binary_only_option_names)
}

fn raise_for_quantitative_binary_only_options(option_names: &[&str]) -> ConfigResult<()> {
    if option_names.is_empty() {
        return Ok(());
    }
    let formatted_option_names =
        option_names.iter().map(|option_name| format!("--{option_name}")).collect::<Vec<_>>().join(", ");
    Err(ConfigError::new(format!(
        "{formatted_option_names} can only be used with --bt; omit binary-only options when using --qt."
    )))
}
