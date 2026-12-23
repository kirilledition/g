"""CUDA component evaluation and compact pseudo-logistic updates for approximate Firth."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from g.compute.regenie2_binary.firth import types as regenie2_binary_firth_types

FIRTH_COMPONENTS_FFI_TARGET = "g.firth.components.v1"
FIRTH_COMPACT_PSEUDO_FFI_TARGET = "g.firth.compact_pseudo.v1"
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


def fit_compact_pseudo_logistic_step(
    *,
    genotype_vector: jax.Array,
    active_sample_mask: jax.Array,
    offset_vector: jax.Array,
    phenotype_vector: jax.Array,
    score_adjustment: jax.Array,
    initial_score: jax.Array,
    initial_genotype_information: jax.Array,
    initial_beta: jax.Array,
    tolerance: jax.Array,
    maximum_iterations: int | jax.Array,
    maximum_step_size: jax.Array,
) -> regenie2_binary_firth_types.ScalarPseudoLogisticState:
    """Solve the 64-sample inner loop on one warp per candidate."""
    budget = jnp.asarray(maximum_iterations, dtype=jnp.int32)
    batch_shape = initial_beta.shape
    sample_shape = (*batch_shape, COMPACT_PSEUDO_SAMPLE_COUNT)
    for vector in (genotype_vector, phenotype_vector, offset_vector):
        if vector.shape != sample_shape or vector.dtype != np.float64:
            raise ValueError("Compact Firth sample vectors must have matching shapes, 64 samples and float64 values.")
    if active_sample_mask.shape != sample_shape or active_sample_mask.dtype != np.bool_:
        raise ValueError("Compact Firth expects a boolean mask matching the sample vectors.")
    for parameter in (
        score_adjustment,
        initial_score,
        initial_genotype_information,
        initial_beta,
        tolerance,
        maximum_step_size,
    ):
        if parameter.shape != batch_shape or parameter.dtype != np.float64:
            raise ValueError("Compact Firth parameters must use float64 and the same batch shape.")
    if budget.shape != batch_shape:
        raise ValueError("Compact Firth iteration budgets must match the batch shape.")
    real_output = jax.ShapeDtypeStruct(batch_shape, np.float64)
    integer_output = jax.ShapeDtypeStruct(batch_shape, np.int32)
    mask_output = jax.ShapeDtypeStruct(batch_shape, np.bool_)
    foreign_outputs = jax.ffi.ffi_call(
        FIRTH_COMPACT_PSEUDO_FFI_TARGET,
        (real_output, real_output, real_output, real_output, integer_output, mask_output, mask_output),
        vmap_method="broadcast_all",
    )(
        genotype_vector,
        active_sample_mask,
        offset_vector,
        phenotype_vector,
        score_adjustment,
        initial_score,
        initial_genotype_information,
        initial_beta,
        tolerance,
        budget,
        maximum_step_size,
    )
    beta, score, genotype_information, previous_step_size, iteration_count, converged, failed = foreign_outputs
    return regenie2_binary_firth_types.ScalarPseudoLogisticState(
        beta=beta,
        score=score,
        genotype_information=genotype_information,
        previous_step_size=previous_step_size,
        iteration_count=iteration_count,
        converged=converged,
        failed=failed,
    )
