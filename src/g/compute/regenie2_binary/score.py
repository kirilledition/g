"""Binary score-test kernels for REGENIE step 2."""

from __future__ import annotations

import typing
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from g.compute.common import genotype, linalg, pvalue
from g.compute.common import result as association_result
from g.compute.regenie2_binary import correction as regenie2_binary_correction
from g.compute.regenie2_binary import design as regenie2_binary_design
from g.compute.regenie2_binary import state as regenie2_binary_state

if typing.TYPE_CHECKING:
    from g.compute.regenie2_binary import result as regenie2_binary_result

SCORE_STATIC_ARGNAMES = (
    "firth_candidate_p_threshold",
    "minimum_variance",
    "relative_variance_tolerance",
)
DECODED_SCORE_SAMPLE_TILE_SIZE = 256


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class IntegerDosageScore:
    """Residual sums that retain small contrasts across sample tiles.

    Attributes:
        products: Variant-by-trait products for each of the three residual parts.
        integer_mask: Variants with only 0, 1 and 2 among all processed dosages.

    """

    products: jax.Array
    integer_mask: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ScoreReduction:
    """Reduced score operands for one variant-major genotype chunk.

    Attributes:
        stacked_product_by_variant: Projection and score products by variant.
        weighted_genotype_sum_squares: Weighted minor-allele sums of squares.
        variable_genotype_mask: Variants with at least two distinct delivered dosages.

    """

    stacked_product_by_variant: jax.Array
    weighted_genotype_sum_squares: jax.Array
    variable_genotype_mask: jax.Array


def reduce_materialized_score_genotypes(
    chromosome_state: regenie2_binary_state.Regenie2MultiBinaryScoreChromosomeState,
    score_genotype_matrix_by_variant: jax.Array,
) -> ScoreReduction:
    """Accumulate both products in float64 before subtracting the projection."""
    # Promoting only the dot results cannot recover precision lost inside a
    # tile. The calling loop bounds the promoted matrices by the tile width.
    dosages = score_genotype_matrix_by_variant.astype(jnp.float64)
    return ScoreReduction(
        stacked_product_by_variant=dosages @ chromosome_state.score_right_hand_matrix.astype(jnp.float64).T,
        weighted_genotype_sum_squares=jnp.einsum(
            "vs,ts->tv",
            dosages * dosages,
            chromosome_state.bernoulli_weight.astype(jnp.float64),
        ),
        variable_genotype_mask=jnp.any(dosages != dosages[:, :1], axis=1),
    )


def reduce_integer_dosage_score(
    dosages: jax.Array,
    residuals: jax.Array,
    sample_count: int,
) -> IntegerDosageScore:
    """Accumulate the same score in parts when dosage multiplication is exact.

    A binary residual is bounded by one. Reserve enough significand bits for
    2 * sample_count unit contributions on the leading fixed-point grid.
    Keep the finer parts separate until all tiles have been added. A single
    fractional dosage anywhere in the row selects the original dot product.
    """
    bits = 53 - (2 * sample_count - 1).bit_length()
    components = regenie2_binary_design.split_matrix(residuals.astype(jnp.float64), bits)
    parts = jnp.concatenate((components.leading, components.middle, components.remainder), axis=0)
    return IntegerDosageScore(
        products=dosages.astype(jnp.float64) @ parts.T,
        integer_mask=jnp.all((dosages == 0.0) | (dosages == 1.0) | (dosages == 2.0), axis=1),
    )


def reduce_tiled_score_genotypes(
    chromosome_state: regenie2_binary_state.Regenie2MultiBinaryScoreChromosomeState,
    raw_genotype_matrix_by_variant: jax.Array,
    genotype_flip_mask: jax.Array,
) -> ScoreReduction:
    """Reduce dosage rows or packed8 pairs without widening a full genotype chunk."""
    sample_count = raw_genotype_matrix_by_variant.shape[1]
    sample_tile_size = min(sample_count, DECODED_SCORE_SAMPLE_TILE_SIZE)
    full_tile_count, tail_size = divmod(sample_count, sample_tile_size)

    def orient_tile(values: jax.Array) -> jax.Array:
        # Packed8 adds a trailing probability-pair axis to the dosage layout.
        if values.ndim == 3:
            return genotype.decode_packed8_probability_pairs_to_regenie_score_genotypes(values, genotype_flip_mask)
        return jnp.where(genotype_flip_mask[:, None], genotype.ALLELE_COUNT_MULTIPLIER - values, values)

    first_dosages = orient_tile(raw_genotype_matrix_by_variant[:, :1])

    def reduce_tile(start: int | jax.Array, width: int) -> ScoreReduction:
        def sample_slice(values: jax.Array) -> jax.Array:
            return jax.lax.dynamic_slice_in_dim(values, start, width, axis=1)

        tile_state = regenie2_binary_state.Regenie2MultiBinaryScoreChromosomeState(
            score_right_hand_matrix=sample_slice(chromosome_state.score_right_hand_matrix),
            bernoulli_weight=sample_slice(chromosome_state.bernoulli_weight),
            null_logistic_converged=chromosome_state.null_logistic_converged,
        )
        tile_dosages = orient_tile(sample_slice(raw_genotype_matrix_by_variant))
        tile = reduce_materialized_score_genotypes(tile_state, tile_dosages)
        # Individually constant tiles can still contain different dosages.
        return ScoreReduction(
            stacked_product_by_variant=tile.stacked_product_by_variant,
            weighted_genotype_sum_squares=tile.weighted_genotype_sum_squares,
            variable_genotype_mask=tile.variable_genotype_mask | (tile_dosages[:, 0] != first_dosages[:, 0]),
        )

    def add_tile(reduction: ScoreReduction, tile: ScoreReduction) -> ScoreReduction:
        return ScoreReduction(
            stacked_product_by_variant=reduction.stacked_product_by_variant + tile.stacked_product_by_variant,
            weighted_genotype_sum_squares=reduction.weighted_genotype_sum_squares + tile.weighted_genotype_sum_squares,
            variable_genotype_mask=reduction.variable_genotype_mask | tile.variable_genotype_mask,
        )

    def accumulate_tile(tile_index: jax.Array, reduction: ScoreReduction) -> ScoreReduction:
        return add_tile(reduction, reduce_tile(tile_index * sample_tile_size, sample_tile_size))

    reduction = reduce_tile(0, sample_tile_size)
    if full_tile_count > 1:
        reduction = jax.lax.fori_loop(1, full_tile_count, accumulate_tile, reduction)
    if tail_size:
        reduction = add_tile(reduction, reduce_tile(full_tile_count * sample_tile_size, tail_size))
    trait_count = chromosome_state.null_logistic_converged.shape[0]
    covariate_count = chromosome_state.score_right_hand_matrix.shape[0] // trait_count - 1
    if covariate_count != 2:
        return reduction

    # On hard calls, each product is exact and has magnitude at most two.
    # At most N rounded additions per path give an absolute error bounded
    # by 2*N**2*eps64 for the supported sample counts. This bound only
    # schedules recomputation. It never truncates or discards a score.
    direct = reduction.stacked_product_by_variant[:, -trait_count:]
    rounding_bound = 2.0 * sample_count**2 * jnp.finfo(jnp.float64).eps
    uncertain = (jnp.abs(direct) <= rounding_bound) & reduction.variable_genotype_mask[:, None]

    def recompute_scores() -> jax.Array:
        def integer_tile(start: int | jax.Array, width: int) -> IntegerDosageScore:
            values = jax.lax.dynamic_slice_in_dim(raw_genotype_matrix_by_variant, start, width, axis=1)
            residuals = jax.lax.dynamic_slice_in_dim(
                chromosome_state.score_right_hand_matrix[-trait_count:], start, width, axis=1
            )
            return reduce_integer_dosage_score(orient_tile(values), residuals, sample_count)

        def add_parts(total: IntegerDosageScore, tile: IntegerDosageScore) -> IntegerDosageScore:
            return IntegerDosageScore(
                products=total.products + tile.products,
                integer_mask=total.integer_mask & tile.integer_mask,
            )

        def accumulate_parts(tile_index: jax.Array, total: IntegerDosageScore) -> IntegerDosageScore:
            return add_parts(total, integer_tile(tile_index * sample_tile_size, sample_tile_size))

        total = integer_tile(0, sample_tile_size)
        if full_tile_count > 1:
            total = jax.lax.fori_loop(1, full_tile_count, accumulate_parts, total)
        if tail_size:
            total = add_parts(total, integer_tile(full_tile_count * sample_tile_size, tail_size))
        leading, middle, remainder = jnp.split(total.products, 3, axis=1)
        return jnp.where(uncertain & total.integer_mask[:, None], (leading + middle) + remainder, direct)

    scores = jax.lax.cond(jnp.any(uncertain), recompute_scores, lambda: direct)
    return ScoreReduction(
        stacked_product_by_variant=jnp.concatenate(
            (reduction.stacked_product_by_variant[:, :-trait_count], scores), axis=1
        ),
        weighted_genotype_sum_squares=reduction.weighted_genotype_sum_squares,
        variable_genotype_mask=reduction.variable_genotype_mask,
    )


def build_multi_binary_score_result(
    chromosome_state: regenie2_binary_state.Regenie2MultiBinaryScoreChromosomeState,
    score_reduction: ScoreReduction,
    genotype_flip_mask: jax.Array,
    firth_candidate_p_threshold: float | None,
    minimum_variance: float,
    relative_variance_tolerance: float,
) -> regenie2_binary_result.Regenie2MultiBinaryScoreChunkResult:
    """Build binary association statistics from stable minor-allele reductions."""
    trait_count = chromosome_state.null_logistic_converged.shape[0]
    covariate_count = (chromosome_state.score_right_hand_matrix.shape[0] // trait_count) - 1
    variant_count = score_reduction.stacked_product_by_variant.shape[0]
    genotype_flip_mask_by_trait_variant = genotype_flip_mask[None, :]
    projection_row_count = trait_count * covariate_count
    projection_coordinates = jnp.reshape(
        score_reduction.stacked_product_by_variant[:, :projection_row_count],
        (variant_count, trait_count, covariate_count),
    )
    projection_coordinates = jnp.transpose(projection_coordinates, (1, 0, 2))
    score = jnp.transpose(
        score_reduction.stacked_product_by_variant[:, projection_row_count:],
        (1, 0),
    )
    projection_sum_squares = jnp.einsum("tvc,tvc->tv", projection_coordinates, projection_coordinates)
    variance = jnp.maximum(score_reduction.weighted_genotype_sum_squares - projection_sum_squares, 0.0)
    null_logistic_converged = chromosome_state.null_logistic_converged[:, None]
    positive_variance_mask = linalg.compute_positive_residual_variance_mask(
        variance,
        score_reduction.weighted_genotype_sum_squares,
        minimum_variance,
        relative_variance_tolerance,
    )
    # Every native design includes an intercept, so a uniform dosage has no
    # residual variance even when rounded projection operands leave it positive.
    statistic_mask = positive_variance_mask & null_logistic_converged & score_reduction.variable_genotype_mask[None, :]
    inverse_variance = jnp.where(statistic_mask, jnp.reciprocal(variance), 0.0)
    beta = jnp.where(
        statistic_mask,
        jnp.where(genotype_flip_mask_by_trait_variant, -score * inverse_variance, score * inverse_variance),
        jnp.nan,
    )
    standard_error = jnp.where(statistic_mask, jnp.sqrt(inverse_variance), jnp.nan)
    chi_squared = jnp.where(
        statistic_mask,
        score * score * inverse_variance,
        jnp.nan,
    )
    log10_p_value = jnp.where(
        statistic_mask,
        pvalue.chi_squared_to_log10_p_value(chi_squared),
        jnp.nan,
    )
    # Validate effects at their output precision. Selection and the paired
    # score-only output must use the same unrounded log probability.
    beta = beta.astype(jnp.float32)
    standard_error = standard_error.astype(jnp.float32)
    valid_mask = (
        statistic_mask
        & jnp.isfinite(beta)
        & jnp.isfinite(standard_error)
        & (standard_error > 0.0)
        & jnp.isfinite(chi_squared)
        & jnp.isfinite(log10_p_value)
    )
    correction_code = regenie2_binary_correction.build_correction_code(
        log10_p_value,
        valid_mask,
        firth_candidate_p_threshold,
    )
    return association_result.AssociationResult(
        beta=jnp.where(valid_mask, beta, jnp.nan),
        standard_error=jnp.where(valid_mask, standard_error, jnp.nan),
        chi_squared=jnp.where(valid_mask, chi_squared, jnp.nan),
        log10_p_value=jnp.where(valid_mask, log10_p_value, jnp.nan),
        correction_code=correction_code,
    )


def compute_multi_binary_score_test_chunk_variant_major(
    chromosome_state: regenie2_binary_state.Regenie2MultiBinaryScoreChromosomeState,
    genotype_matrix_by_variant: jax.Array,
    firth_candidate_p_threshold: float | None,
    minimum_variance: float,
    relative_variance_tolerance: float,
    native_genotype_mean: jax.Array | None,
) -> regenie2_binary_result.Regenie2MultiBinaryScoreChunkResult:
    """Compute batched binary score tests for trait-major states and variant-major genotypes.

    Args:
        chromosome_state: Trait-major chromosome-specific null model state.
        genotype_matrix_by_variant: Variant-major dosage matrix.
        firth_candidate_p_threshold: Firth candidate threshold, or ``None`` for score-only execution.
        minimum_variance: Absolute variance floor.
        relative_variance_tolerance: Relative variance floor multiplier.
        native_genotype_mean: Optional native per-variant genotype mean.

    Returns:
        Trait-major score-test result for the chunk.

    """
    raw_genotype_matrix_by_variant = jnp.asarray(genotype_matrix_by_variant, dtype=jnp.float32)
    genotype_mean = genotype.compute_diploid_genotype_mean(
        raw_genotype_matrix_by_variant,
        native_genotype_mean,
    )
    genotype_flip_mask = genotype_mean > 1.0
    return build_multi_binary_score_result(
        chromosome_state,
        reduce_tiled_score_genotypes(
            chromosome_state,
            raw_genotype_matrix_by_variant,
            genotype_flip_mask,
        ),
        genotype_flip_mask,
        firth_candidate_p_threshold,
        minimum_variance,
        relative_variance_tolerance,
    )


@jax.jit(static_argnames=SCORE_STATIC_ARGNAMES)
def compute_multi_binary_score_test_oriented_variant_major(
    chromosome_state: regenie2_binary_state.Regenie2MultiBinaryScoreChromosomeState,
    genotype_matrix_by_variant: jax.Array,
    firth_candidate_p_threshold: float | None,
    minimum_variance: float,
    relative_variance_tolerance: float,
    native_genotype_mean: jax.Array,
) -> regenie2_binary_result.Regenie2MultiBinaryScoreChunkResult:
    """Score native minor-allele dosages and restore the original effect direction."""
    # Native delivery already oriented the dosages before float32 rounding.
    # The supplied means still refer to the reported allele.
    genotype_flip_mask = native_genotype_mean > 1.0
    return build_multi_binary_score_result(
        chromosome_state,
        reduce_tiled_score_genotypes(
            chromosome_state,
            genotype_matrix_by_variant,
            jnp.zeros_like(genotype_flip_mask),
        ),
        genotype_flip_mask,
        firth_candidate_p_threshold,
        minimum_variance,
        relative_variance_tolerance,
    )


def compute_multi_binary_score_test_packed8_with_flip_mask(
    chromosome_state: regenie2_binary_state.Regenie2MultiBinaryScoreChromosomeState,
    packed_probability_pairs_by_variant: jax.Array,
    genotype_flip_mask: jax.Array,
    firth_candidate_p_threshold: float | None,
    minimum_variance: float,
    relative_variance_tolerance: float,
) -> regenie2_binary_result.Regenie2MultiBinaryScoreChunkResult:
    """Compute packed8 scores from an established REGENIE allele orientation."""
    return build_multi_binary_score_result(
        chromosome_state,
        reduce_tiled_score_genotypes(
            chromosome_state,
            packed_probability_pairs_by_variant,
            genotype_flip_mask,
        ),
        genotype_flip_mask,
        firth_candidate_p_threshold,
        minimum_variance,
        relative_variance_tolerance,
    )


compute_multi_binary_score_test_variant_major = jax.jit(
    compute_multi_binary_score_test_chunk_variant_major,
    static_argnames=SCORE_STATIC_ARGNAMES,
)

compute_multi_binary_score_test_variant_major_donating_inputs = jax.jit(
    compute_multi_binary_score_test_chunk_variant_major,
    static_argnames=SCORE_STATIC_ARGNAMES,
    donate_argnames=("native_genotype_mean",),
)


def compute_multi_binary_score_test_packed8_core(
    chromosome_state: regenie2_binary_state.Regenie2MultiBinaryScoreChromosomeState,
    packed_probability_pairs_by_variant: jax.Array,
    firth_candidate_p_threshold: float | None,
    minimum_variance: float,
    relative_variance_tolerance: float,
    native_genotype_mean: jax.Array | None,
) -> regenie2_binary_result.Regenie2MultiBinaryScoreChunkResult:
    """Decode packed8 genotypes and compute binary score statistics."""
    raw_genotype_matrix_by_variant = genotype.decode_packed8_probability_pairs_to_variant_major_dosage(
        packed_probability_pairs_by_variant
    )
    genotype_mean = genotype.compute_diploid_genotype_mean(
        raw_genotype_matrix_by_variant,
        native_genotype_mean,
    )
    return compute_multi_binary_score_test_packed8_with_flip_mask(
        chromosome_state=chromosome_state,
        packed_probability_pairs_by_variant=packed_probability_pairs_by_variant,
        genotype_flip_mask=genotype_mean > 1.0,
        firth_candidate_p_threshold=firth_candidate_p_threshold,
        minimum_variance=minimum_variance,
        relative_variance_tolerance=relative_variance_tolerance,
    )


compute_multi_binary_score_test_packed8 = jax.jit(
    compute_multi_binary_score_test_packed8_core,
    static_argnames=SCORE_STATIC_ARGNAMES,
)

compute_multi_binary_score_test_packed8_donating_inputs = jax.jit(
    compute_multi_binary_score_test_packed8_core,
    static_argnames=SCORE_STATIC_ARGNAMES,
    donate_argnames=("native_genotype_mean",),
)
