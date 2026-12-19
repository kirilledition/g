"""Linear score-test kernels for REGENIE step 2."""

from __future__ import annotations

import functools
import typing

import jax
import jax.numpy as jnp

from g import types
from g.compute.common import genotype, linalg, pvalue
from g.compute.common import result as association_result

if typing.TYPE_CHECKING:
    from g.compute.regenie2_linear import state as regenie2_linear_state


type Regenie2MultiLinearChunkResult = association_result.AssociationResult[jax.Array, jax.Array]


@functools.partial(
    jax.jit,
    static_argnames=("linear_minimum_variance", "linear_relative_variance_tolerance"),
    donate_argnames=(
        "native_genotype_mean",
        "genotype_imputed_dosage_square_sum",
    ),
)
def compute_multi_linear_chunk_packed8_donating_inputs(
    chromosome_state: regenie2_linear_state.Regenie2MultiLinearChromosomeState,
    packed_probability_pairs_by_variant: jax.Array,
    native_genotype_mean: jax.Array | None,
    genotype_imputed_dosage_square_sum: jax.Array | None,
    linear_minimum_variance: float,
    linear_relative_variance_tolerance: float,
) -> Regenie2MultiLinearChunkResult:
    """Decode packed8 probabilities and compute multi-trait quantitative statistics."""
    genotype_matrix_by_variant = genotype.decode_packed8_probability_pairs_to_variant_major_dosage(
        packed_probability_pairs_by_variant
    )
    return compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=genotype_matrix_by_variant,
        native_genotype_mean=native_genotype_mean,
        genotype_imputed_dosage_square_sum=genotype_imputed_dosage_square_sum,
        linear_minimum_variance=linear_minimum_variance,
        linear_relative_variance_tolerance=linear_relative_variance_tolerance,
    )


def compute_regenie2_linear_chunk_trait_major_variant_major_core(
    *,
    chromosome_state: regenie2_linear_state.Regenie2MultiLinearChromosomeState,
    genotype_matrix_by_variant: jax.Array,
    native_genotype_mean: jax.Array | None,
    genotype_imputed_dosage_square_sum: jax.Array | None,
    linear_minimum_variance: float,
    linear_relative_variance_tolerance: float,
) -> Regenie2MultiLinearChunkResult:
    """Compute linear score-test statistics for trait-major residuals and variant-major genotypes."""
    genotype_matrix_by_variant_compute = jnp.asarray(genotype_matrix_by_variant, dtype=jnp.float32)
    genotype_mean = genotype.compute_diploid_genotype_mean(
        genotype_matrix_by_variant_compute,
        native_genotype_mean,
    )
    # A constant shift preserves the residualized genotype only when the
    # covariate span contains that constant.
    shift_genotype = chromosome_state.has_leading_intercept & (genotype_mean > 1.0)
    genotype_offset = jnp.where(shift_genotype, genotype.ALLELE_COUNT_MULTIPLIER, 0.0)
    normalized_genotype_matrix_by_variant = genotype_matrix_by_variant_compute - genotype_offset[:, None]
    # Reconstructing shifted squares from float32 native moments subtracts
    # quantities proportional to the cohort size and can erase rare alleles.
    # Reduce the shifted dosages directly; raw native squares remain safe to
    # reuse when no allele shift is needed.
    genotype_sum_squares_compute = jnp.einsum(
        "ij,ij->i",
        normalized_genotype_matrix_by_variant,
        normalized_genotype_matrix_by_variant,
    )
    if native_genotype_mean is not None and genotype_imputed_dosage_square_sum is not None:
        genotype_sum_squares_compute = jnp.where(
            genotype_offset == 0.0,
            jnp.asarray(genotype_imputed_dosage_square_sum, dtype=jnp.float32),
            genotype_sum_squares_compute,
        )
    covariate_count = chromosome_state.adjusted_residual_projection_coordinate_matrix.shape[1]
    stacked_projection_product = chromosome_state.score_left_hand_matrix @ normalized_genotype_matrix_by_variant.T
    covariate_projection_coordinates = stacked_projection_product[:covariate_count, :]
    raw_covariance_with_phenotype = stacked_projection_product[covariate_count:, :]
    covariance_with_phenotype = raw_covariance_with_phenotype - (
        chromosome_state.adjusted_residual_projection_coordinate_matrix @ covariate_projection_coordinates
    )

    projection_sum_squares = jnp.einsum(
        "ij,ij->j",
        covariate_projection_coordinates,
        covariate_projection_coordinates,
    )
    genotype_residual_sum_squares = jnp.maximum(genotype_sum_squares_compute - projection_sum_squares, 0.0)
    # The intercept absorbs every constant dosage exactly. Subtracting two
    # independently rounded sums can otherwise leave spurious variance.
    varying_dosage = jnp.any(genotype_matrix_by_variant_compute != genotype_matrix_by_variant_compute[:, :1], axis=1)
    identifiable_genotype = ~chromosome_state.has_leading_intercept | varying_dosage
    positive_genotype_residual_mask = identifiable_genotype & linalg.compute_positive_residual_variance_mask(
        genotype_residual_sum_squares,
        genotype_sum_squares_compute,
        minimum_variance=linear_minimum_variance,
        relative_variance_tolerance=linear_relative_variance_tolerance,
    )
    genotype_residual_sum_squares_inverse = jnp.where(
        positive_genotype_residual_mask,
        jnp.reciprocal(genotype_residual_sum_squares),
        0.0,
    )
    covariance_squared = covariance_with_phenotype * covariance_with_phenotype
    beta = jnp.where(
        positive_genotype_residual_mask[None, :],
        covariance_with_phenotype * genotype_residual_sum_squares_inverse[None, :],
        jnp.nan,
    )
    null_mean_squared_error = chromosome_state.adjusted_residual_sum_squares / chromosome_state.degrees_of_freedom
    positive_null_mean_squared_error_mask = jnp.isfinite(null_mean_squared_error) & (null_mean_squared_error > 0.0)
    valid_statistic_mask = positive_genotype_residual_mask[None, :] & positive_null_mean_squared_error_mask[:, None]
    standard_error = jnp.where(
        valid_statistic_mask,
        jnp.sqrt(null_mean_squared_error[:, None] * genotype_residual_sum_squares_inverse[None, :]),
        jnp.nan,
    )
    chi_squared = jnp.where(
        valid_statistic_mask,
        covariance_squared * genotype_residual_sum_squares_inverse[None, :] / null_mean_squared_error[:, None],
        jnp.nan,
    )
    log10_p_value = pvalue.chi_squared_to_log10_p_value(chi_squared)
    # Finite inputs can still overflow float32 score products. The native
    # writer treats absent codes as success, so classify every trait and variant.
    score_success = (
        valid_statistic_mask
        & jnp.isfinite(beta)
        & jnp.isfinite(standard_error)
        & (standard_error > 0.0)
        & jnp.isfinite(chi_squared)
        & (chi_squared >= 0.0)
        & jnp.isfinite(log10_p_value)
        & (log10_p_value >= 0.0)
    )
    return association_result.AssociationResult(
        beta=jnp.where(jnp.isfinite(beta), beta, jnp.nan),
        standard_error=jnp.where(score_success, standard_error, jnp.nan),
        chi_squared=jnp.where(score_success, chi_squared, jnp.nan),
        log10_p_value=jnp.where(score_success, log10_p_value, jnp.nan),
        correction_code=jnp.where(
            score_success,
            types.BinaryCorrectionCode.SCORE_SUCCESS.value,
            types.BinaryCorrectionCode.SCORE_FAILED.value,
        ).astype(jnp.uint8),
    )


compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs = jax.jit(
    compute_regenie2_linear_chunk_trait_major_variant_major_core,
    static_argnames=("linear_minimum_variance", "linear_relative_variance_tolerance"),
    donate_argnames=("native_genotype_mean", "genotype_imputed_dosage_square_sum"),
)
