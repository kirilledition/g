"""Linear score-test kernels for REGENIE step 2."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from g.compute.common import genotype, linalg, pvalue
from g.compute.common import result as association_result
from g.compute.regenie2_linear import state as regenie2_linear_state

type Regenie2MultiLinearChunkResult = association_result.AssociationResult[jax.Array, None]


CUDA_TRAIT_TILE_SIZE = 8
LINEAR_STATIC_ARGUMENTS = ("linear_minimum_variance", "linear_relative_variance_tolerance")


def compute_multi_linear_chunk_packed8_core(
    chromosome_state: regenie2_linear_state.Regenie2MultiLinearChromosomeState,
    packed_probability_pairs_by_variant: jax.Array,
    native_genotype_mean: jax.Array,
    genotype_imputed_dosage_square_sum: jax.Array,
    linear_minimum_variance: float,
    linear_relative_variance_tolerance: float,
) -> Regenie2MultiLinearChunkResult:
    """Decode packed8 probabilities and compute multi-trait quantitative statistics."""
    regenie2_linear_state.require_linear_precision()
    genotype_matrix_by_variant = genotype.decode_packed8_linear_dosage(packed_probability_pairs_by_variant)
    return compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=genotype_matrix_by_variant,
        native_genotype_mean=native_genotype_mean,
        genotype_imputed_dosage_square_sum=genotype_imputed_dosage_square_sum,
        linear_minimum_variance=linear_minimum_variance,
        linear_relative_variance_tolerance=linear_relative_variance_tolerance,
    )


compute_multi_linear_chunk_packed8 = jax.jit(
    compute_multi_linear_chunk_packed8_core,
    static_argnames=LINEAR_STATIC_ARGUMENTS,
)
compute_multi_linear_chunk_packed8_donating_inputs = jax.jit(
    compute_multi_linear_chunk_packed8_core,
    static_argnames=LINEAR_STATIC_ARGUMENTS,
    donate_argnames=("native_genotype_mean", "genotype_imputed_dosage_square_sum"),
)


def resolve_genotype_variance_boundary(
    chromosome_state: regenie2_linear_state.Regenie2MultiLinearChromosomeState,
    normalized_dosages: jax.Array,
    projection_coordinates: jax.Array,
    genotype_sum_squares: jax.Array,
    projection_sum_squares: jax.Array,
    minimum_variance: float,
    relative_variance_tolerance: float,
) -> jax.Array:
    """Refine norms vulnerable to cancellation or a reversal of the variance decision."""
    residual_sum_squares = jnp.maximum(genotype_sum_squares - projection_sum_squares, 0.0)
    floor = jnp.maximum(minimum_variance, relative_variance_tolerance * genotype_sum_squares)
    # Squaring an N-term projection roughly doubles the dot-product roundoff.
    # This scale selects arithmetic only. The final exclusive floors are unchanged.
    sample_count = normalized_dosages.shape[1]
    epsilon = jnp.finfo(jnp.float64).eps
    resolution = 2 * sample_count * epsilon * (genotype_sum_squares + projection_sum_squares)
    # Above the floor a stable decision can still hide an inaccurate coefficient.
    # Refine if the estimated cancellation risks half the significant bits.
    near_floor = jnp.abs(residual_sum_squares - floor) <= resolution
    inaccurate = (residual_sum_squares > floor) & (resolution > jnp.sqrt(epsilon) * residual_sum_squares)
    uncertain = near_floor | inaccurate

    def recompute() -> jax.Array:
        # Compact only the indices. Process one selected row at a time so a
        # borderline variant never allocates another full dosage matrix.
        selected = jnp.nonzero(uncertain, size=uncertain.size)[0]

        def refine_row(position: jax.Array, norms: jax.Array) -> jax.Array:
            variant = selected[position]
            scaled_coefficients = jax.lax.linalg.triangular_solve(
                chromosome_state.triangular_factor, projection_coordinates[:, variant, None], left_side=True
            )
            coefficients = scaled_coefficients[:, 0] / chromosome_state.covariate_column_norms

            # Reconstruct from the design itself. Even an exact projection
            # onto a rounded QR basis can straddle the original decision.
            def subtract_column(column: jax.Array, residuals: jax.Array) -> jax.Array:
                # The leading parts have at most 26 significant bits each,
                # so their product is exact in binary64. Subtract it first
                # to keep the low terms when dosage and fit nearly cancel.
                design = chromosome_state.centered_covariate_matrix[:, column]
                coefficient = coefficients[column]
                design_high = jax.lax.reduce_precision(design, exponent_bits=11, mantissa_bits=25)
                coefficient_high = jax.lax.reduce_precision(coefficient, exponent_bits=11, mantissa_bits=25)
                remainder = (design - design_high) * coefficient + design_high * (coefficient - coefficient_high)
                return (residuals - design_high * coefficient_high) - remainder

            residuals = jax.lax.fori_loop(0, coefficients.size, subtract_column, normalized_dosages[variant])
            direct = regenie2_linear_state.stable_row_sum_squares(residuals[None, :])[0]
            # A leading intercept spans every constant row exactly. QR
            # roundoff alone must never turn it into an estimable variant.
            row = normalized_dosages[variant]
            constant_in_design = chromosome_state.has_leading_intercept & jnp.all(row == row[0])
            return norms.at[variant].set(jnp.where(constant_in_design, 0.0, direct))

        return jax.lax.fori_loop(0, jnp.count_nonzero(uncertain), refine_row, residual_sum_squares)

    return jax.lax.cond(jnp.any(uncertain), recompute, lambda: residual_sum_squares)


def project_score_rows(score_rows: jax.Array, variant_rows: jax.Array) -> jax.Array:
    """Keep the short-block reduction order on CPU."""
    if variant_rows.shape[0] < 8:
        return jax.lax.map(lambda row: variant_rows @ row, score_rows)
    return score_rows @ variant_rows.T


def fixed_height_rows(rows: jax.Array, height: int) -> jax.Array:
    """Pad the leading dimension and group independent score rows into tiles."""
    padding = (-rows.shape[0]) % height
    widths = [(0, padding)] + [(0, 0)] * (rows.ndim - 1)
    padded = jax.lax.optimization_barrier(jnp.pad(rows, widths))
    return padded.reshape(-1, height, *rows.shape[1:])


def project_cuda_score_rows(score_rows: jax.Array, variant_rows: jax.Array, covariate_count: int) -> jax.Array:
    """Keep shared covariate and phenotype contractions independent of panel size."""
    # The first tile includes all covariates. Reuse their projection for the
    # entire panel and leave the variant and participant dimensions intact.
    tiles = fixed_height_rows(score_rows, covariate_count + CUDA_TRAIT_TILE_SIZE)
    products = jax.lax.map(lambda tile: jax.lax.optimization_barrier(tile @ variant_rows.T), tiles)
    return products.reshape(-1, variant_rows.shape[0])[: score_rows.shape[0]]


def compute_regenie2_linear_chunk_trait_major_variant_major_core(
    *,
    chromosome_state: regenie2_linear_state.Regenie2MultiLinearChromosomeState,
    genotype_matrix_by_variant: jax.Array,
    native_genotype_mean: jax.Array,
    genotype_imputed_dosage_square_sum: jax.Array,
    linear_minimum_variance: float,
    linear_relative_variance_tolerance: float,
) -> Regenie2MultiLinearChunkResult:
    """Compute linear score-test statistics for trait-major residuals and variant-major genotypes."""
    regenie2_linear_state.require_linear_precision()
    genotype_matrix_by_variant_compute = jnp.asarray(genotype_matrix_by_variant, dtype=jnp.float64)
    genotype_mean = jnp.asarray(native_genotype_mean, dtype=jnp.float64)
    # A constant shift leaves residualized dosage unchanged only when
    # the design absorbs that constant. Native alignment adds an intercept.
    shift_dosage = chromosome_state.has_leading_intercept & (genotype_mean > 1.0)
    genotype_offset = jnp.where(shift_dosage, genotype.ALLELE_COUNT_MULTIPLIER, 0.0)
    normalized_genotype_matrix_by_variant = genotype_matrix_by_variant_compute - genotype_offset[:, None]
    # Reconstructing shifted squares from rounded native moments subtracts
    # quantities proportional to the cohort size and can erase rare alleles.
    # Reduce the shifted dosages directly; raw native squares remain safe to
    # reuse when no allele shift is needed.
    shifted_sum_squares = jnp.einsum(
        "ij,ij->i",
        normalized_genotype_matrix_by_variant,
        normalized_genotype_matrix_by_variant,
    )
    genotype_sum_squares_compute = jnp.where(
        genotype_offset == 0.0,
        jnp.asarray(genotype_imputed_dosage_square_sum, dtype=jnp.float64),
        shifted_sum_squares,
    )
    covariate_count = chromosome_state.adjusted_residual_projection_coordinate_matrix.shape[1]
    score_rows = chromosome_state.score_left_hand_matrix
    stacked_projection_product = jax.lax.platform_dependent(
        cuda=lambda: project_cuda_score_rows(score_rows, normalized_genotype_matrix_by_variant, covariate_count),
        default=lambda: project_score_rows(score_rows, normalized_genotype_matrix_by_variant),
    )
    covariate_projection_coordinates = stacked_projection_product[:covariate_count, :]
    raw_covariance_with_phenotype = stacked_projection_product[covariate_count:, :]
    projection_sum_squares = jnp.einsum(
        "ij,ij->j",
        covariate_projection_coordinates,
        covariate_projection_coordinates,
    )
    genotype_residual_sum_squares = resolve_genotype_variance_boundary(
        chromosome_state,
        normalized_genotype_matrix_by_variant,
        covariate_projection_coordinates,
        genotype_sum_squares_compute,
        projection_sum_squares,
        linear_minimum_variance,
        linear_relative_variance_tolerance,
    )
    positive_genotype_residual_mask = linalg.compute_positive_residual_variance_mask(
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
    response_coordinates = chromosome_state.adjusted_residual_projection_coordinate_matrix
    adjusted_squares = chromosome_state.adjusted_residual_sum_squares
    inverse_degrees_of_freedom = jnp.reciprocal(chromosome_state.degrees_of_freedom)

    def evaluate_panel(
        covariance: jax.Array, correction: jax.Array, sum_squares: jax.Array
    ) -> Regenie2MultiLinearChunkResult:
        return compute_linear_statistics(
            covariance - correction,
            sum_squares * inverse_degrees_of_freedom,
            genotype_residual_sum_squares_inverse,
            positive_genotype_residual_mask,
        )

    def standard_panel() -> Regenie2MultiLinearChunkResult:
        correction = project_score_rows(response_coordinates, covariate_projection_coordinates.T)
        return evaluate_panel(raw_covariance_with_phenotype, correction, adjusted_squares)

    def cuda_panel() -> Regenie2MultiLinearChunkResult:
        # Keep the tile through the final statistics. Slicing earlier lets
        # XLA fuse the one-trait correction differently from a wider panel.
        def evaluate_tile(inputs: tuple[jax.Array, jax.Array, jax.Array]) -> Regenie2MultiLinearChunkResult:
            covariance, coordinates, sum_squares = inputs
            correction = jax.lax.optimization_barrier(coordinates @ covariate_projection_coordinates)
            return jax.lax.optimization_barrier(evaluate_panel(covariance, correction, sum_squares))

        tiles = (
            fixed_height_rows(raw_covariance_with_phenotype, CUDA_TRAIT_TILE_SIZE),
            fixed_height_rows(response_coordinates, CUDA_TRAIT_TILE_SIZE),
            fixed_height_rows(adjusted_squares, CUDA_TRAIT_TILE_SIZE),
        )
        estimates = jax.lax.map(evaluate_tile, tiles)
        trait_count, variant_count = raw_covariance_with_phenotype.shape
        return jax.tree.map(lambda field: field.reshape(-1, variant_count)[:trait_count], estimates)

    return jax.lax.platform_dependent(cuda=cuda_panel, default=standard_panel)


def compute_linear_statistics(
    covariance_with_phenotype: jax.Array,
    null_mean_squared_error: jax.Array,
    genotype_residual_sum_squares_inverse: jax.Array,
    positive_genotype_residual_mask: jax.Array,
) -> Regenie2MultiLinearChunkResult:
    """Compute all four statistics from projected covariance and shared genotype norms."""
    covariance_squared = covariance_with_phenotype * covariance_with_phenotype
    beta = jnp.where(
        positive_genotype_residual_mask[None, :],
        covariance_with_phenotype * genotype_residual_sum_squares_inverse[None, :],
        jnp.nan,
    )
    positive_null_mean_squared_error_mask = null_mean_squared_error > 0.0
    standard_error = jnp.where(
        positive_genotype_residual_mask[None, :] & positive_null_mean_squared_error_mask[:, None],
        jnp.sqrt(null_mean_squared_error[:, None] * genotype_residual_sum_squares_inverse[None, :]),
        jnp.nan,
    )
    valid_statistic_mask = positive_genotype_residual_mask[None, :] & positive_null_mean_squared_error_mask[:, None]
    chi_squared = jnp.where(
        valid_statistic_mask,
        covariance_squared * genotype_residual_sum_squares_inverse[None, :] / null_mean_squared_error[:, None],
        jnp.nan,
    )
    log10_p_value = jnp.where(
        valid_statistic_mask,
        pvalue.chi_squared_to_log10_p_value_with_order(chi_squared, series_order=8),
        jnp.nan,
    )
    return association_result.AssociationResult(
        beta=beta,
        standard_error=standard_error,
        chi_squared=chi_squared,
        log10_p_value=log10_p_value,
        correction_code=None,
    )


compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs = jax.jit(
    compute_regenie2_linear_chunk_trait_major_variant_major_core,
    static_argnames=("linear_minimum_variance", "linear_relative_variance_tolerance"),
    donate_argnames=("native_genotype_mean", "genotype_imputed_dosage_square_sum"),
)
