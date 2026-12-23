"""CUDA component evaluation and batched Firth iterations for approximate Firth."""

from __future__ import annotations

import jax
import numpy as np

from g.compute.regenie2_binary.firth import types as regenie2_binary_firth_types

FIRTH_COMPONENTS_FFI_TARGET = "g.firth.components.v1"
FIRTH_SOLVER_FFI_TARGET = "g.firth.solver.v1"
COMPACT_PSEUDO_SAMPLE_COUNT = 64
DENSE_PSEUDO_MINIMUM = 129
DENSE_PSEUDO_MAXIMUM = 16_384


def supports_pseudo_solver(sample_count: int) -> bool:
    """Restrict the CUDA loop to widths with a matching XLA reduction tree."""
    return sample_count == COMPACT_PSEUDO_SAMPLE_COUNT or DENSE_PSEUDO_MINIMUM <= sample_count <= DENSE_PSEUDO_MAXIMUM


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


def solve_firth(
    initial_state: regenie2_binary_firth_types.ScalarApproximateFirthInitialState,
    *,
    newton: bool,
) -> regenie2_binary_firth_types.ScalarFirthOutcome:
    """Run pseudo-Firth or Newton iterations with one CUDA block per candidate."""
    components = initial_state.components
    parameters = initial_state.solver_parameters
    batch_shape = initial_state.beta.shape
    sample_shape = initial_state.genotype_vector.shape
    if len(sample_shape) != len(batch_shape) + 1 or sample_shape[:-1] != batch_shape or sample_shape[-1] <= 0:
        raise ValueError("Firth expects one sample vector per candidate.")
    if not newton and not supports_pseudo_solver(sample_shape[-1]):
        raise ValueError("Unsupported CUDA pseudo-Firth sample count.")
    if newton:
        inner_budget = parameters.line_search_maximum_attempts
        outer_budget = parameters.newton_raphson_maximum_iterations
    else:
        inner_budget = parameters.pseudo_inner_maximum_iterations
        outer_budget = parameters.pseudo_maximum_iterations
    for vector in (initial_state.genotype_vector, initial_state.phenotype_vector, initial_state.offset_vector):
        if vector.shape != sample_shape or vector.dtype != np.float64:
            raise ValueError("Firth sample vectors must have matching shapes and float64 values.")
    if initial_state.active_sample_mask.shape != sample_shape or initial_state.active_sample_mask.dtype != np.bool_:
        raise ValueError("Firth expects a boolean mask matching the sample vectors.")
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
            raise ValueError("Firth parameters must use float64 and the same batch shape.")
    for budget in (inner_budget, outer_budget):
        if budget.shape != batch_shape or budget.dtype != np.int32:
            raise ValueError("Firth iteration budgets must use int32 and the same batch shape.")
    if components.valid.shape != batch_shape or components.valid.dtype != np.bool_:
        raise ValueError("Firth validity must be a boolean per candidate.")
    real_output = jax.ShapeDtypeStruct(batch_shape, np.float64)
    mask_output = jax.ShapeDtypeStruct(batch_shape, np.bool_)
    foreign_outputs = jax.ffi.ffi_call(
        FIRTH_SOLVER_FFI_TARGET,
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
        inner_budget,
        parameters.maximum_step_size,
        outer_budget,
        initial_state.non_active_deviance,
        parameters.minimum_variance,
        components.penalized_deviance,
        components.valid,
        newton=newton,
    )
    beta, information, penalized_deviance, converged, failed = foreign_outputs
    return regenie2_binary_firth_types.ScalarFirthOutcome(
        beta=beta,
        genotype_information=information,
        penalized_deviance=penalized_deviance,
        converged=converged,
        failed=failed,
    )
