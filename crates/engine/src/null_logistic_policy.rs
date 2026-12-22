//! Native null-logistic nonconvergence policy.

use g_plan::NullLogisticNonconvergencePolicy;

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum NullLogisticNonconvergenceAction {
    Continue,
    Warn { message: String, nonconverged_count: usize },
    Fail(String),
}

#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub(crate) enum NullLogisticPolicyError {
    #[error("Null logistic convergence flags must contain at least one value.")]
    EmptyConvergenceFlags,
    #[error(
        "Null logistic phenotype name count ({phenotype_name_count}) must match convergence flag count ({convergence_flag_count})."
    )]
    PhenotypeNameCountMismatch { phenotype_name_count: usize, convergence_flag_count: usize },
}

/// Apply the policy to one convergence flag per phenotype in group order.
///
/// # Errors
///
/// Returns an error when the flags are empty or do not match the phenotype names.
pub(crate) fn plan_null_logistic_nonconvergence(
    chromosome: &str,
    convergence_flags: &[bool],
    phenotype_names: &[String],
    policy: NullLogisticNonconvergencePolicy,
) -> Result<NullLogisticNonconvergenceAction, NullLogisticPolicyError> {
    if convergence_flags.is_empty() {
        return Err(NullLogisticPolicyError::EmptyConvergenceFlags);
    }
    if phenotype_names.len() != convergence_flags.len() {
        return Err(NullLogisticPolicyError::PhenotypeNameCountMismatch {
            phenotype_name_count: phenotype_names.len(),
            convergence_flag_count: convergence_flags.len(),
        });
    }
    let failed_traits = phenotype_names
        .iter()
        .zip(convergence_flags)
        .filter_map(|(name, &converged)| (!converged).then_some(name.as_str()))
        .collect::<Vec<_>>();
    if failed_traits.is_empty() {
        return Ok(NullLogisticNonconvergenceAction::Continue);
    }
    let mut message = format!(
        "Binary null logistic model did not converge for chromosome {chromosome}: {}.",
        failed_traits.join(", ")
    );
    Ok(match policy {
        NullLogisticNonconvergencePolicy::Fail => NullLogisticNonconvergenceAction::Fail(message),
        NullLogisticNonconvergencePolicy::Warn => {
            message.push_str(" Continuing because --null_logistic_nonconvergence_policy=warn.");
            NullLogisticNonconvergenceAction::Warn { message, nonconverged_count: failed_traits.len() }
        }
    })
}
