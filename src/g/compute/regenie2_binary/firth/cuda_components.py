"""CUDA component evaluation and compact pseudo-Firth solves for approximate Firth."""

from __future__ import annotations

import jax
import numpy as np

from g.compute.regenie2_binary.firth import types as regenie2_binary_firth_types

FIRTH_COMPONENTS_FFI_TARGET = "g.firth.components.v1"
FIRTH_COMPACT_PSEUDO_FFI_TARGET = "g.firth.compact_pseudo.v2"
COMPACT_PSEUDO_SAMPLE_COUNT = 64


def compute_scalar_firth_components(
    *,
    phenotype_vector: jax.Array,
    genotype_vector: jax.Array,
    offset_vector: jax.Array,
    active_sample_mask: jax.Array,
    non_active_deviance: jax.Array,
    beta: jax.Array,
    minimum_variance: jax.Array,
) -> regenie2_binary_firth_types.ScalarFirthComponents:
    """Compute one lane through the vectorizable CUDA FFI."""
    output_shape = beta.shape
    foreign_outputs = jax.ffi.ffi_call(
        FIRTH_COMPONENTS_FFI_TARGET,
        (
            jax.ShapeDtypeStruct(output_shape, np.float64),
            jax.ShapeDtypeStruct(output_shape, np.float64),
            jax.ShapeDtypeStruct(output_shape, np.float64),
            jax.ShapeDtypeStruct(output_shape, np.float64),
            jax.ShapeDtypeStruct(output_shape, np.bool_),
        ),
        vmap_method="broadcast_all",
    )(
        phenotype_vector,
        genotype_vector,
        offset_vector,
        active_sample_mask,
        non_active_deviance,
        beta,
        minimum_variance,
    )
    genotype_information, score_adjustment, penalized_deviance, score, valid = foreign_outputs
    return regenie2_binary_firth_types.ScalarFirthComponents(
        genotype_information=genotype_information,
        score_adjustment=score_adjustment,
        penalized_deviance=penalized_deviance,
        score=score,
        valid=valid,
    )


def solve_compact_pseudo_firth(
    initial_state: regenie2_binary_firth_types.ScalarApproximateFirthInitialState,
) -> regenie2_binary_firth_types.ScalarPseudoFirthOutcome:
    """Keep both iteration loops on one warp for each 64-position candidate."""
    components = initial_state.components
    parameters = initial_state.solver_parameters
    batch_shape = initial_state.beta.shape
    sample_shape = (*batch_shape, COMPACT_PSEUDO_SAMPLE_COUNT)
    for vector in (initial_state.genotype_vector, initial_state.phenotype_vector, initial_state.offset_vector):
        if vector.shape != sample_shape or vector.dtype != np.float64:
            raise ValueError("Compact Firth sample vectors must have matching shapes, 64 samples and float64 values.")
    if initial_state.active_sample_mask.shape != sample_shape or initial_state.active_sample_mask.dtype != np.bool_:
        raise ValueError("Compact Firth expects a boolean mask matching the sample vectors.")
    for value in (
        initial_state.beta,
        components.score_adjustment,
        components.score,
        components.genotype_information,
        components.penalized_deviance,
        initial_state.non_active_deviance,
        parameters.tolerance,
        parameters.maximum_step_size,
        parameters.minimum_variance,
    ):
        if value.shape != batch_shape or value.dtype != np.float64:
            raise ValueError("Compact Firth parameters must use float64 and the same batch shape.")
    for budget in (parameters.pseudo_inner_maximum_iterations, parameters.pseudo_maximum_iterations):
        if budget.shape != batch_shape or budget.dtype != np.int32:
            raise ValueError("Compact Firth iteration budgets must use int32 and the same batch shape.")
    if components.valid.shape != batch_shape or components.valid.dtype != np.bool_:
        raise ValueError("Compact Firth validity must be a boolean per candidate.")
    real_output = jax.ShapeDtypeStruct(batch_shape, np.float64)
    mask_output = jax.ShapeDtypeStruct(batch_shape, np.bool_)
    foreign_outputs = jax.ffi.ffi_call(
        FIRTH_COMPACT_PSEUDO_FFI_TARGET,
        (real_output, real_output, real_output, mask_output, mask_output),
        vmap_method="broadcast_all",
    )(
        initial_state.genotype_vector,
        initial_state.active_sample_mask,
        initial_state.offset_vector,
        initial_state.phenotype_vector,
        components.score_adjustment,
        components.score,
        components.genotype_information,
        initial_state.beta,
        parameters.tolerance,
        parameters.pseudo_inner_maximum_iterations,
        parameters.maximum_step_size,
        parameters.pseudo_maximum_iterations,
        initial_state.non_active_deviance,
        parameters.minimum_variance,
        components.penalized_deviance,
        components.valid,
    )
    beta, information, penalized_deviance, converged, failed = foreign_outputs
    return regenie2_binary_firth_types.ScalarPseudoFirthOutcome(
        beta=beta,
        genotype_information=information,
        penalized_deviance=penalized_deviance,
        converged=converged,
        failed=failed,
    )
