"""Linear state preparation for REGENIE step 2."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Regenie2MultiLinearState:
    """Precomputed state for multi-trait REGENIE step 2 linear association.

    Attributes:
        whitened_covariate_transpose: Float64 orthonormal covariate basis transpose.
        phenotype_residual_matrix: Float64 trait-major residuals after covariate projection.
        phenotype_residual_scales: Null-model residual scales in the original phenotype units.
        degrees_of_freedom: Null-model residual degrees of freedom.
        has_leading_intercept: Whether a constant dosage shift lies in the leading covariate's span.
        centered_covariate_matrix: Original design after optional centering.
        covariate_column_norms: Norms used to scale the design before QR.
        triangular_factor: Upper triangular factor of the normalized design.

    """

    whitened_covariate_transpose: jax.Array
    phenotype_residual_matrix: jax.Array
    phenotype_residual_scales: jax.Array
    degrees_of_freedom: jax.Array
    has_leading_intercept: jax.Array
    centered_covariate_matrix: jax.Array
    covariate_column_norms: jax.Array
    triangular_factor: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Regenie2MultiLinearChromosomeState:
    """Chromosome-specific multi-trait linear state.

    Attributes:
        adjusted_residual_projection_coordinate_matrix: Per-trait projection onto whitened covariates.
        score_left_hand_matrix: Stacked left-hand matrix multiplied by genotype chunks.
        adjusted_residual_sum_squares: Per-trait sums of squares of the covariate residual minus the
            rescaled LOCO prediction, before projecting that difference onto the covariate complement.
        degrees_of_freedom: Null-model residual degrees of freedom.
        has_leading_intercept: Whether a constant dosage shift lies in the leading covariate's span.
        centered_covariate_matrix: Original design after optional centering.
        covariate_column_norms: Norms used to scale the design before QR.
        triangular_factor: Upper triangular factor of the normalized design.

    """

    adjusted_residual_projection_coordinate_matrix: jax.Array
    score_left_hand_matrix: jax.Array
    adjusted_residual_sum_squares: jax.Array
    degrees_of_freedom: jax.Array
    has_leading_intercept: jax.Array
    centered_covariate_matrix: jax.Array
    covariate_column_norms: jax.Array
    triangular_factor: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PreparedLinearState:
    """Numerical group preparation and its deferred rank-validation flag.

    Attributes:
        state: Prepared covariate basis and phenotype residuals.
        has_full_column_rank: Whether conditioning preserves a valid design.

    """

    state: Regenie2MultiLinearState
    has_full_column_rank: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LinearTraitResiduals:
    """Residual vector and standard deviation for one quantitative trait."""

    values: jax.Array
    scale: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class AdjustedLinearTrait:
    """One chromosome's full null norm and projected response for scoring."""

    sum_squares: jax.Array
    projected_values: jax.Array
    coordinates: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PreparedLinearChromosome:
    """New chromosome-specific arrays, excluding the group's shared design."""

    adjusted_residual_projection_coordinate_matrix: jax.Array
    score_left_hand_matrix: jax.Array
    adjusted_residual_sum_squares: jax.Array


def require_linear_precision() -> None:
    """Reject silent narrowing at the boundary of each quantitative JAX trace."""
    if not jax.config.x64_enabled:
        raise RuntimeError("Quantitative association requires JAX 64-bit mode (JAX_ENABLE_X64=true).")


def stable_row_sum_squares(values: jax.Array) -> jax.Array:
    """Accumulate each squared row using a common high-part grid.

    Adding a positive anchor at least twice as large as the row sum rounds
    all squares onto integer multiples of its ulp. The high parts then sum
    exactly in any reduction order. The low parts capture the discarded
    roundoff, which matters when the phenotype scale multiplies large LOCO
    predictions. Both operations are linear in the number of samples.
    """
    squares = jax.lax.optimization_barrier(jnp.square(values))
    anchor = (2 * values.shape[1]) * jnp.max(squares, axis=1, keepdims=True)
    anchor = jnp.where(anchor <= jnp.finfo(jnp.float64).max / 2, anchor, 0.0)
    high = jax.lax.optimization_barrier(anchor + squares) - anchor
    low = squares - high
    return jnp.sum(high, axis=1) + jnp.sum(low, axis=1)


def project_residuals_at_float64_resolution(
    values: jax.Array,
    orthonormal_covariate_transpose: jax.Array,
    source_values: jax.Array,
) -> jax.Array:
    """Remove covariate components and discard unresolved projection roundoff.

    Args:
        values: Float64 trait-major values with any preliminary fit removed.
        orthonormal_covariate_transpose: Float64 orthonormal covariate basis transpose.
        source_values: Original trait-major values defining the resolution of the projection.

    Returns:
        Explicit residuals, with rows zeroed when their norm is no larger than
        the float64 projection resolution relative to their source norm.

    """
    projection_coordinates = values @ orthonormal_covariate_transpose.T
    residuals = values - projection_coordinates @ orthonormal_covariate_transpose
    source_norms = jnp.linalg.norm(source_values, axis=1)
    residual_norms = jnp.linalg.norm(residuals, axis=1)
    relative_resolution = max(orthonormal_covariate_transpose.shape) * jnp.finfo(jnp.float64).eps
    resolved_residual_mask = residual_norms > relative_resolution * source_norms
    return jnp.where(resolved_residual_mask[:, None], residuals, 0.0)


def pad_single_trait(values: jax.Array) -> jax.Array:
    """Keep a real loop for one trait without changing any participant axis.

    XLA can replace a one-iteration map with a differently ordered reduction.
    The dummy trait is processed independently and discarded before scoring.
    """
    if values.shape[0] == 1:
        return jnp.concatenate([values, jnp.zeros_like(values)], axis=0)
    return values


def build_multi_linear_state(
    covariate_matrix: jax.Array,
    phenotype_matrix: jax.Array,
) -> Regenie2MultiLinearState:
    """Build a stable shared covariate basis and phenotype residuals.

    Raises:
        ValueError: If the design is rank deficient or leaves no residual degrees of freedom.

    """
    require_linear_precision()
    covariate_matrix_compute = jnp.asarray(covariate_matrix, dtype=jnp.float64)
    phenotype_matrix_compute = jnp.asarray(phenotype_matrix, dtype=jnp.float64)
    sample_count = covariate_matrix_compute.shape[0]
    covariate_parameter_count = covariate_matrix_compute.shape[1]
    degrees_of_freedom = sample_count - covariate_parameter_count
    if degrees_of_freedom <= 0:
        raise ValueError("Covariate design must leave positive residual degrees of freedom.")
    prepared_state = prepare_multi_linear_state(covariate_matrix_compute, phenotype_matrix_compute)
    if not bool(prepared_state.has_full_column_rank):
        raise ValueError("Covariate design must have full column rank after centering and scaling.")
    return prepared_state.state


@jax.jit
def prepare_multi_linear_state(
    covariate_matrix_compute: jax.Array,
    phenotype_matrix_compute: jax.Array,
) -> PreparedLinearState:
    """Compile float64 conditioning, rank evaluation, and residual preparation."""
    require_linear_precision()
    covariate_matrix_compute = jnp.asarray(covariate_matrix_compute, dtype=jnp.float64)
    phenotype_matrix_compute = jnp.asarray(phenotype_matrix_compute, dtype=jnp.float64)
    sample_count = covariate_matrix_compute.shape[0]
    covariate_parameter_count = covariate_matrix_compute.shape[1]

    # Native alignment supplies a leading intercept. Center only in its span;
    # a caller without that intercept must retain the original column space.
    leading_covariate = covariate_matrix_compute[:, 0]
    has_leading_intercept = jnp.all(leading_covariate == leading_covariate[0]) & (leading_covariate[0] != 0.0)
    covariate_offsets = (
        jnp.where(
            has_leading_intercept,
            jnp.mean(covariate_matrix_compute, axis=0),
            0.0,
        )
        .at[0]
        .set(0.0)
    )
    centered_covariate_matrix = covariate_matrix_compute - covariate_offsets[None, :]
    covariate_column_norms = jnp.linalg.norm(centered_covariate_matrix, axis=0)
    normalized_covariate_matrix = centered_covariate_matrix / jnp.where(
        covariate_column_norms > 0.0,
        covariate_column_norms,
        1.0,
    )
    orthonormal_covariate_matrix, triangular_factor = jnp.linalg.qr(normalized_covariate_matrix, mode="reduced")
    singular_values = jnp.linalg.svd(triangular_factor, compute_uv=False)
    rank_tolerance = max(sample_count, covariate_parameter_count) * jnp.finfo(jnp.float64).eps * singular_values[0]
    has_full_column_rank = jnp.all(jnp.isfinite(singular_values) & (singular_values > rank_tolerance))
    whitened_covariate_transpose = orthonormal_covariate_matrix.T
    degrees_of_freedom = jnp.asarray(sample_count - covariate_parameter_count, dtype=jnp.float64)

    def prepare_trait(phenotype: jax.Array) -> LinearTraitResiduals:
        """Fit one trait against the shared design with a fixed reduction shape."""
        phenotype_offset = jnp.where(has_leading_intercept, jnp.mean(phenotype), 0.0)
        centered_phenotype = phenotype - phenotype_offset
        scaled_coefficients = jax.lax.linalg.triangular_solve(
            triangular_factor, whitened_covariate_transpose @ centered_phenotype[:, None], left_side=True
        )
        # Evaluate the fit using the original columns, then remove any
        # component left in the covariate span by rounding the coefficients.
        coefficients = scaled_coefficients.T / covariate_column_norms[None, :]
        initial_residuals = centered_phenotype[None, :] - coefficients @ centered_covariate_matrix.T
        residuals = project_residuals_at_float64_resolution(
            initial_residuals, whitened_covariate_transpose, phenotype[None, :]
        )
        scale = jnp.sqrt(stable_row_sum_squares(residuals)[0] / degrees_of_freedom)
        return LinearTraitResiduals(values=residuals[0], scale=scale)

    # Vectorizing these reductions can change their summation order with the
    # panel width. Keep the shared factorization outside the trait loop.
    trait_count = phenotype_matrix_compute.shape[0]
    traits = jax.lax.map(prepare_trait, pad_single_trait(phenotype_matrix_compute))
    return PreparedLinearState(
        state=Regenie2MultiLinearState(
            whitened_covariate_transpose=whitened_covariate_transpose,
            phenotype_residual_matrix=traits.values[:trait_count],
            phenotype_residual_scales=traits.scale[:trait_count],
            degrees_of_freedom=degrees_of_freedom,
            has_leading_intercept=has_leading_intercept,
            centered_covariate_matrix=centered_covariate_matrix,
            covariate_column_norms=covariate_column_norms,
            triangular_factor=triangular_factor,
        ),
        has_full_column_rank=has_full_column_rank,
    )


def build_multi_linear_chromosome_state(
    state: Regenie2MultiLinearState,
    loco_prediction_matrix: jax.Array,
) -> Regenie2MultiLinearChromosomeState:
    """Build chromosome-specific trait-major residual state reused across chunks."""
    require_linear_precision()
    loco_prediction_matrix_compute = jnp.asarray(loco_prediction_matrix, dtype=jnp.float64)
    # REGENIE trains QT predictions on standardized covariate residuals.
    # Dispatch multiplication separately so both backends round the LOCO
    # offset to binary64 before subtraction, regardless of FMA contraction.
    phenotype_offsets = state.phenotype_residual_scales[:, None] * loco_prediction_matrix_compute
    prepared = prepare_linear_chromosome_state(state, phenotype_offsets)
    # Reuse the design buffers directly. Returning them through the compiled
    # chromosome function would copy the full matrix for every chromosome.
    return Regenie2MultiLinearChromosomeState(
        adjusted_residual_projection_coordinate_matrix=prepared.adjusted_residual_projection_coordinate_matrix,
        score_left_hand_matrix=prepared.score_left_hand_matrix,
        adjusted_residual_sum_squares=prepared.adjusted_residual_sum_squares,
        degrees_of_freedom=state.degrees_of_freedom,
        has_leading_intercept=state.has_leading_intercept,
        centered_covariate_matrix=state.centered_covariate_matrix,
        covariate_column_norms=state.covariate_column_norms,
        triangular_factor=state.triangular_factor,
    )


@jax.jit
def prepare_linear_chromosome_state(
    state: Regenie2MultiLinearState,
    phenotype_offsets: jax.Array,
) -> PreparedLinearChromosome:
    """Project the adjusted response with LOCO offsets in phenotype units."""
    require_linear_precision()
    adjusted_values = state.phenotype_residual_matrix - phenotype_offsets
    relative_resolution = max(state.whitened_covariate_transpose.shape) * jnp.finfo(jnp.float64).eps
    squared_resolution = state.degrees_of_freedom * jnp.square(relative_resolution * state.phenotype_residual_scales)

    def prepare_trait(inputs: tuple[jax.Array, jax.Array]) -> AdjustedLinearTrait:
        """Use the full adjusted norm for variance and project only the score."""
        values, resolution = inputs
        sum_squares = stable_row_sum_squares(values[None, :])[0]
        # An exact LOCO fit may leave roundoff on the original trait scale.
        resolved = sum_squares > resolution
        adjusted = jnp.where(resolved, values[None, :], 0.0)
        projected = project_residuals_at_float64_resolution(adjusted, state.whitened_covariate_transpose, adjusted)
        coordinates = projected @ state.whitened_covariate_transpose.T
        return AdjustedLinearTrait(
            sum_squares=jnp.where(resolved, sum_squares, 0.0),
            projected_values=projected[0],
            coordinates=coordinates[0],
        )

    # Match the single-trait reduction order before stacking the scoring rows.
    trait_count = adjusted_values.shape[0]
    traits = jax.lax.map(prepare_trait, (pad_single_trait(adjusted_values), pad_single_trait(squared_resolution)))
    return PreparedLinearChromosome(
        adjusted_residual_projection_coordinate_matrix=traits.coordinates[:trait_count],
        score_left_hand_matrix=jnp.concatenate(
            [state.whitened_covariate_transpose, traits.projected_values[:trait_count]], axis=0
        ),
        adjusted_residual_sum_squares=traits.sum_squares[:trait_count],
    )
