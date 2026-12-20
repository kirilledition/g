"""Linear score-test kernels for REGENIE step 2."""

from __future__ import annotations

import functools
import typing
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from g import types
from g.compute.common import genotype, linalg, pvalue
from g.compute.common import result as association_result

if typing.TYPE_CHECKING:
    from g.compute.regenie2_linear import state as regenie2_linear_state


type Regenie2MultiLinearChunkResult = association_result.AssociationResult[jax.Array, jax.Array, jax.Array]

# Limit a promoted genotype tile to 32 MiB, or a single variant for larger cohorts.
MAXIMUM_TILE_DOSAGES = 4 * 1024 * 1024


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LinearScoreReduction:
    """Per-variant reductions retained after each genotype tile.

    Attributes:
        projection_product: Genotype products with the covariate basis and adjusted phenotypes.
        genotype_sum_squares: Sum of squared dosages in the same orientation as the products.
        genotype_residual_sum_squares: Squared norms after projecting out the covariate basis.
        identifiable_genotype: Whether an intercept leaves any possible variation.

    """

    projection_product: jax.Array
    genotype_sum_squares: jax.Array
    genotype_residual_sum_squares: jax.Array
    identifiable_genotype: jax.Array


def compute_genotype_residual_sum_squares(
    normalized_dosages: jax.Array,
    genotype_sum_squares: jax.Array,
    covariate_basis: jax.Array,
    projection_coordinates: jax.Array,
    identifiable_genotype: jax.Array,
) -> jax.Array:
    """Recompute ill-conditioned residual norms directly within the current tile."""
    projection_sum_squares = jnp.sum(jnp.square(projection_coordinates), axis=1)
    residual_sum_squares = jnp.maximum(genotype_sum_squares - projection_sum_squares, 0.0)

    # An N-term dot product can accumulate error on the scale of N * eps
    # times the unprojected norm squared. If this could affect a float32
    # output, change only the arithmetic used to evaluate the residual norm.
    sample_count = normalized_dosages.shape[1]
    reduction_resolution = sample_count * jnp.finfo(normalized_dosages.dtype).eps * genotype_sum_squares
    output_resolution = jnp.finfo(jnp.float32).eps * residual_sum_squares
    refine = identifiable_genotype & (reduction_resolution > output_resolution)

    def explicit_residual_sum_squares() -> jax.Array:
        residuals = normalized_dosages - projection_coordinates @ covariate_basis
        direct = jnp.sum(jnp.square(residuals), axis=1)
        return jnp.where(refine, direct, residual_sum_squares)

    return jax.lax.cond(jnp.any(refine), explicit_residual_sum_squares, lambda: residual_sum_squares)


def reduce_linear_score_genotypes(
    chromosome_state: regenie2_linear_state.Regenie2MultiLinearChromosomeState,
    genotype_values: jax.Array,
    native_genotype_mean: jax.Array | None,
    genotype_imputed_dosage_square_sum: jax.Array | None,
    *,
    native_oriented_dosage: bool,
) -> LinearScoreReduction:
    """Project dosage or packed8 rows in bounded tiles at the precision of the QR basis."""
    if native_oriented_dosage and (native_genotype_mean is None or genotype_values.ndim != 2):
        raise ValueError("Native oriented dosages require a matrix and the original ALT means.")
    covariate_count = chromosome_state.adjusted_residual_projection_coordinate_matrix.shape[1]

    def reduce_rows(inputs: tuple[jax.Array, jax.Array | None, jax.Array | None]) -> LinearScoreReduction:
        values, native_means, native_square_sums = inputs
        # Decode inside the tile so packed8 delivery needs no chunk-sized dosage copy.
        if values.ndim == 3:
            values = genotype.decode_packed8_probability_pairs_to_variant_major_dosage(values)
        dosages = values.astype(chromosome_state.score_left_hand_matrix.dtype)
        genotype_means = jnp.mean(dosages, axis=1) if native_means is None else native_means
        # Only a design with an intercept absorbs the constant shift.
        shift_genotype = chromosome_state.has_leading_intercept & (genotype_means > 1.0)
        if native_oriented_dosage:
            # With an intercept ALT - 2 equals -REF. Recovering ALT first can
            # round away enough of a rare REF to change the variance decision.
            alternate_offset = jnp.where(chromosome_state.has_leading_intercept, 0.0, genotype.ALLELE_COUNT_MULTIPLIER)
            normalized_dosages = jnp.where((genotype_means > 1.0)[:, None], alternate_offset - dosages, dosages)
        else:
            normalized_dosages = dosages - jnp.where(shift_genotype, genotype.ALLELE_COUNT_MULTIPLIER, 0.0)[:, None]
        # A rounded square sum can lose most of the variance left after
        # subtracting the covariate projection, even without an allele shift.
        genotype_sum_squares = jnp.sum(jnp.square(normalized_dosages), axis=1)
        if native_means is not None and native_square_sums is not None and native_square_sums.dtype == dosages.dtype:
            genotype_sum_squares = jnp.where(shift_genotype, genotype_sum_squares, native_square_sums)
        projection_product = normalized_dosages @ chromosome_state.score_left_hand_matrix.T
        # An intercept absorbs every constant dosage exactly.
        identifiable_genotype = ~chromosome_state.has_leading_intercept | jnp.any(values != values[:, :1], axis=1)
        return LinearScoreReduction(
            projection_product=projection_product,
            genotype_sum_squares=genotype_sum_squares,
            genotype_residual_sum_squares=compute_genotype_residual_sum_squares(
                normalized_dosages,
                genotype_sum_squares,
                chromosome_state.score_left_hand_matrix[:covariate_count],
                projection_product[:, :covariate_count],
                identifiable_genotype,
            ),
            identifiable_genotype=identifiable_genotype,
        )

    variant_count, sample_count = genotype_values.shape[:2]
    tile_size = max(1, MAXIMUM_TILE_DOSAGES // sample_count)
    inputs = (genotype_values, native_genotype_mean, genotype_imputed_dosage_square_sum)
    if variant_count <= tile_size:
        return reduce_rows(inputs)

    # Mapping slices by index avoids an extra copy of the chunk prefix when
    # the number of rows is not a multiple of the maximum tile size.
    tile_count = (variant_count + tile_size - 1) // tile_size
    tile_size = (variant_count + tile_count - 1) // tile_count

    def reduce_tile(tile_index: jax.Array) -> LinearScoreReduction:
        def select_tile(values: jax.Array) -> jax.Array:
            return jax.lax.dynamic_slice_in_dim(values, tile_index * tile_size, tile_size, axis=0)

        return reduce_rows(jax.tree.map(select_tile, inputs))

    tiled = jax.lax.map(reduce_tile, jnp.arange(tile_count))

    def flatten_tiles(values: jax.Array) -> jax.Array:
        # Dynamic slice clamps the final start to a full tile. Drop any overlap.
        if tile_count * tile_size == variant_count:
            return values.reshape((variant_count, *values.shape[2:]))
        first_tiles = values[:-1].reshape((-1, *values.shape[2:]))
        overlap = tile_count * tile_size - variant_count
        return jnp.concatenate([first_tiles, values[-1, overlap:]], axis=0)

    return jax.tree.map(flatten_tiles, tiled)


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
    return compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=packed_probability_pairs_by_variant,
        native_oriented_dosage=False,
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
    native_oriented_dosage: bool,
) -> Regenie2MultiLinearChunkResult:
    """Compute linear score-test statistics for trait-major residuals and variant-major genotypes."""
    reduction = reduce_linear_score_genotypes(
        chromosome_state,
        genotype_matrix_by_variant,
        native_genotype_mean,
        genotype_imputed_dosage_square_sum,
        native_oriented_dosage=native_oriented_dosage,
    )
    covariate_count = chromosome_state.adjusted_residual_projection_coordinate_matrix.shape[1]
    stacked_projection_product = reduction.projection_product.T
    covariate_projection_coordinates = stacked_projection_product[:covariate_count, :]
    raw_covariance_with_phenotype = stacked_projection_product[covariate_count:, :]
    covariance_with_phenotype = raw_covariance_with_phenotype - (
        chromosome_state.adjusted_residual_projection_coordinate_matrix @ covariate_projection_coordinates
    )

    genotype_residual_sum_squares = reduction.genotype_residual_sum_squares
    positive_genotype_residual_mask = reduction.identifiable_genotype & linalg.compute_positive_residual_variance_mask(
        genotype_residual_sum_squares,
        reduction.genotype_sum_squares,
        minimum_variance=linear_minimum_variance,
        relative_variance_tolerance=linear_relative_variance_tolerance,
    )
    genotype_residual_sum_squares_inverse = jnp.where(
        positive_genotype_residual_mask,
        jnp.reciprocal(genotype_residual_sum_squares),
        0.0,
    )
    covariance_squared = jnp.square(covariance_with_phenotype)
    beta = jnp.where(
        positive_genotype_residual_mask[None, :],
        covariance_with_phenotype * genotype_residual_sum_squares_inverse[None, :],
        jnp.nan,
    ).astype(jnp.float32)
    null_mean_squared_error = chromosome_state.adjusted_residual_sum_squares / chromosome_state.degrees_of_freedom
    positive_null_mean_squared_error_mask = jnp.isfinite(null_mean_squared_error) & (null_mean_squared_error > 0.0)
    valid_statistic_mask = positive_genotype_residual_mask[None, :] & positive_null_mean_squared_error_mask[:, None]
    standard_error = jnp.where(
        valid_statistic_mask,
        jnp.sqrt(null_mean_squared_error[:, None] * genotype_residual_sum_squares_inverse[None, :]),
        jnp.nan,
    ).astype(jnp.float32)
    chi_squared = jnp.where(
        valid_statistic_mask,
        covariance_squared * genotype_residual_sum_squares_inverse[None, :] / null_mean_squared_error[:, None],
        jnp.nan,
    )
    log10_p_value = pvalue.chi_squared_to_log10_p_value(chi_squared)
    # Preserve float32 eligibility checks while retaining both float64
    # statistics for decisions near significance thresholds.
    eligibility_chi_squared = chi_squared.astype(jnp.float32)
    eligibility_log10_p_value = log10_p_value.astype(jnp.float32)
    score_success = (
        valid_statistic_mask
        & jnp.isfinite(covariance_squared.astype(jnp.float32))
        & jnp.isfinite(beta)
        & jnp.isfinite(standard_error)
        & (standard_error > 0.0)
        & jnp.isfinite(eligibility_chi_squared)
        & (eligibility_chi_squared >= 0.0)
        & jnp.isfinite(eligibility_log10_p_value)
        & (eligibility_log10_p_value >= 0.0)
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
    static_argnames=("linear_minimum_variance", "linear_relative_variance_tolerance", "native_oriented_dosage"),
    donate_argnames=("native_genotype_mean", "genotype_imputed_dosage_square_sum"),
)
