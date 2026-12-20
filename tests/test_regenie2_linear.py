"""Correctness tests for shared and quantitative REGENIE kernels."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

import tests.numerical
from g import types
from g.compute.common import genotype, linalg, pvalue
from g.compute.regenie2_linear import score as regenie2_linear_score
from g.compute.regenie2_linear import state as regenie2_linear_state

# The independent oracle uses float64. Effects retain their float32 output.
# These exclusive per-statistic bounds exceed twice the largest measured
# cross-host maxima (5.48e-7, 1.03e-7, 4.52e-6, and 1.24e-6 respectively).
# That headroom covers architecture-dependent float32 lowering of this
# eight-sample fixture while keeping each statistic independently constrained.
LINEAR_BETA_ABSOLUTE_TOLERANCE = 1.2e-6
LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE = 2.2e-7
LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE = 1.0e-5
LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE = 2.6e-6


@dataclass(frozen=True)
class LinearFixture:
    """Deterministic inputs spanning allele orientation and LOCO projection."""

    covariate_matrix: npt.NDArray[np.float64]
    phenotype_matrix: npt.NDArray[np.float64]
    loco_prediction_matrix: npt.NDArray[np.float64]
    genotype_matrix_by_variant: npt.NDArray[np.float64]


@dataclass(frozen=True)
class LinearReferenceResult:
    """Independent NumPy result for one multi-trait linear chunk."""

    beta: npt.NDArray[np.float64]
    standard_error: npt.NDArray[np.float64]
    chi_squared: npt.NDArray[np.float64]
    log10_p_value: npt.NDArray[np.float64]


def build_linear_fixture() -> LinearFixture:
    """Build a full-rank fixture with ordinary and high-frequency variants."""
    return LinearFixture(
        covariate_matrix=np.asarray(
            [
                [1.0, -1.5],
                [1.0, -1.0],
                [1.0, -0.5],
                [1.0, 0.0],
                [1.0, 0.5],
                [1.0, 1.0],
                [1.0, 1.5],
                [1.0, 2.0],
            ],
            dtype=np.float64,
        ),
        phenotype_matrix=np.asarray(
            [
                [1.2, 0.7, 1.6, 2.4, 2.0, 3.1, 2.8, 4.2],
                [-0.4, 0.6, -0.1, 1.1, 0.8, 0.2, 1.8, 1.4],
            ],
            dtype=np.float64,
        ),
        loco_prediction_matrix=np.asarray(
            [
                [0.10, -0.05, 0.00, 0.08, -0.04, 0.02, -0.03, 0.06],
                [-0.03, 0.04, -0.02, 0.01, 0.05, -0.06, 0.02, -0.01],
            ],
            dtype=np.float64,
        ),
        genotype_matrix_by_variant=np.asarray(
            [
                [0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 1.0, 2.0],
                [2.0, 2.0, 1.0, 2.0, 1.5, 1.0, 1.0, 0.0],
                [0.2, 1.1, 0.4, 1.8, 0.7, 1.5, 0.1, 1.2],
            ],
            dtype=np.float64,
        ),
    )


def compute_negative_log10_chi_square_probability(
    chi_squared: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Evaluate the one-degree-of-freedom chi-square tail independently."""
    flat_probabilities = [math.erfc(math.sqrt(float(value) / 2.0)) for value in chi_squared.ravel()]
    probabilities = np.asarray(flat_probabilities, dtype=np.float64).reshape(chi_squared.shape)
    return -np.log10(probabilities)


def compute_linear_reference(fixture: LinearFixture) -> LinearReferenceResult:
    """Compute the current quantitative contract with independent NumPy algebra."""
    return compute_linear_reference_with_genotype_statistics(
        fixture=fixture,
        genotype_means=np.mean(fixture.genotype_matrix_by_variant, axis=1),
        imputed_dosage_square_sum=None,
    )


def compute_linear_reference_with_genotype_statistics(
    *,
    fixture: LinearFixture,
    genotype_means: npt.NDArray[np.float64],
    imputed_dosage_square_sum: npt.NDArray[np.float64] | None,
) -> LinearReferenceResult:
    """Compute quantitative statistics with explicit native genotype moments."""
    covariates = fixture.covariate_matrix
    phenotypes = fixture.phenotype_matrix
    conditioned_covariates = covariates.copy()
    has_leading_intercept = np.all(covariates[:, 0] == covariates[0, 0]) and covariates[0, 0] != 0.0
    if has_leading_intercept:
        conditioned_covariates[:, 1:] -= np.mean(conditioned_covariates[:, 1:], axis=0)
    conditioned_covariates /= np.linalg.norm(conditioned_covariates, axis=0)
    orthonormal_covariates, _, _ = np.linalg.svd(conditioned_covariates, full_matrices=False)
    whitened_covariate_transpose = orthonormal_covariates.T
    phenotype_residual_matrix = phenotypes - (phenotypes @ orthonormal_covariates) @ whitened_covariate_transpose
    degrees_of_freedom = covariates.shape[0] - covariates.shape[1]
    phenotype_scale = np.linalg.norm(phenotype_residual_matrix, axis=1) / math.sqrt(degrees_of_freedom)
    # Upstream standardizes the residual phenotype before subtracting Step 1
    # predictions, then converts the reported coefficients back to trait units.
    standardized_adjusted = phenotype_residual_matrix / phenotype_scale[:, None] - fixture.loco_prediction_matrix
    adjusted_residual_matrix = standardized_adjusted * phenotype_scale[:, None]
    residual_projection_coordinates = adjusted_residual_matrix @ whitened_covariate_transpose.T
    projected_adjusted_residual_matrix = adjusted_residual_matrix - (
        residual_projection_coordinates @ whitened_covariate_transpose
    )
    adjusted_residual_sum_squares = np.sum(adjusted_residual_matrix**2, axis=1)

    genotype_offsets = np.where(has_leading_intercept & (genotype_means > 1.0), 2.0, 0.0)
    normalized_genotypes = fixture.genotype_matrix_by_variant - genotype_offsets[:, None]
    genotype_sum_squares = np.sum(normalized_genotypes**2, axis=1)
    if imputed_dosage_square_sum is not None:
        genotype_sum_squares = np.where(
            genotype_offsets == 0.0,
            imputed_dosage_square_sum,
            genotype_sum_squares,
        )
    genotype_projection_coordinates = whitened_covariate_transpose @ normalized_genotypes.T
    genotype_residual_sum_squares = genotype_sum_squares - np.sum(genotype_projection_coordinates**2, axis=0)
    covariance = projected_adjusted_residual_matrix @ normalized_genotypes.T
    null_mean_squared_error = adjusted_residual_sum_squares / degrees_of_freedom

    beta = covariance / genotype_residual_sum_squares[None, :]
    standard_error = np.sqrt(null_mean_squared_error[:, None] / genotype_residual_sum_squares[None, :])
    chi_squared = covariance**2 / genotype_residual_sum_squares[None, :] / null_mean_squared_error[:, None]
    return LinearReferenceResult(
        beta=beta,
        standard_error=standard_error,
        chi_squared=chi_squared,
        log10_p_value=compute_negative_log10_chi_square_probability(chi_squared),
    )


def build_linear_chromosome_state(
    fixture: LinearFixture,
) -> regenie2_linear_state.Regenie2MultiLinearChromosomeState:
    """Build the production state for the deterministic fixture."""
    shared_state = regenie2_linear_state.build_multi_linear_state(
        covariate_matrix=jnp.asarray(fixture.covariate_matrix, dtype=jnp.float32),
        phenotype_matrix=jnp.asarray(fixture.phenotype_matrix, dtype=jnp.float32),
    )
    return regenie2_linear_state.build_multi_linear_chromosome_state(
        state=shared_state,
        loco_prediction_matrix=jnp.asarray(fixture.loco_prediction_matrix, dtype=jnp.float32),
    )


def assert_linear_statistics_match_reference(
    observed: regenie2_linear_score.Regenie2MultiLinearChunkResult,
    reference: LinearReferenceResult,
) -> None:
    """Apply the existing per-statistic accuracy bounds to a regression fixture."""
    tests.numerical.assert_absolute_difference_less_than(
        observed.beta,
        reference.beta,
        LINEAR_BETA_ABSOLUTE_TOLERANCE,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.standard_error,
        reference.standard_error,
        LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.chi_squared,
        reference.chi_squared,
        LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.log10_p_value,
        reference.log10_p_value,
        LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE,
    )


def test_packed8_decode_matches_probability_definition() -> None:
    """Decode probability bytes through the BGEN eight-bit dosage equation."""
    packed_probabilities = jnp.asarray(
        [[[255, 0], [0, 0], [0, 255], [64, 127]]],
        dtype=jnp.uint8,
    )

    observed = genotype.decode_packed8_probability_pairs_to_variant_major_dosage(packed_probabilities)

    # GPU float32 division can round 510 / 255 to the predecessor of 2.0,
    # one epsilon away. The exclusive bound admits that rounding error while
    # rejecting a two-step error immediately below 2.0.
    tests.numerical.assert_absolute_difference_less_than(
        observed,
        np.asarray([[0.0, 2.0, 1.0, 1.0]], dtype=np.float64),
        2.0 * float(np.finfo(np.float32).eps),
    )


def test_regenie_allele_flip_is_strictly_above_mean_one() -> None:
    """Preserve REGENIE's strict high-frequency allele orientation boundary."""
    genotype_matrix = jnp.asarray(
        [
            [0.0, 1.0, 2.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.5, 2.0],
        ],
        dtype=jnp.float32,
    )

    result = genotype.build_regenie_flipped_genotypes(genotype_matrix, native_genotype_mean=None)

    np.testing.assert_array_equal(np.asarray(result.flip_mask), np.asarray([False, False, True]))
    tests.numerical.assert_absolute_difference_less_than(
        result.genotype_matrix_by_variant,
        np.asarray(
            [
                [0.0, 1.0, 2.0],
                [1.0, 1.0, 1.0],
                [1.0, 0.5, 0.0],
            ],
            dtype=np.float64,
        ),
        1.0e-7,
    )


def test_positive_variance_mask_uses_exclusive_absolute_and_relative_floors() -> None:
    """Reject values equal to either numerical variance floor."""
    observed = linalg.compute_positive_residual_variance_mask(
        variance=jnp.asarray([1.0e-6, 1.1e-6, 2.0e-3, 2.1e-3]),
        reference_sum_squares=jnp.asarray([1.0e-4, 1.0e-4, 2.0, 2.0]),
        minimum_variance=1.0e-6,
        relative_variance_tolerance=1.0e-3,
    )

    np.testing.assert_array_equal(np.asarray(observed), np.asarray([False, True, False, True]))


def test_positive_definite_solve_matches_numpy() -> None:
    """Solve vector and matrix right-hand sides from one Cholesky factor."""
    coefficient_matrix = np.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)
    right_hand_side = np.asarray([[1.0, 2.0], [3.0, -1.0]], dtype=np.float64)
    observed = linalg.solve_positive_definite_system(
        jnp.asarray(np.linalg.cholesky(coefficient_matrix)),
        jnp.asarray(right_hand_side),
    )

    tests.numerical.assert_absolute_difference_less_than(
        observed,
        np.linalg.solve(coefficient_matrix, right_hand_side),
        1.0e-12,
    )


def test_chi_squared_tail_matches_erfc_reference_and_clamps_negative_input() -> None:
    """Match the analytic one-degree-of-freedom survival function."""
    chi_squared = np.asarray([-1.0, 0.0, 1.0, 4.0, 9.0], dtype=np.float64)
    safe_chi_squared = np.maximum(chi_squared, 0.0)
    reference = compute_negative_log10_chi_square_probability(safe_chi_squared)

    observed = pvalue.chi_squared_to_log10_p_value(jnp.asarray(chi_squared))

    tests.numerical.assert_absolute_difference_less_than(observed, reference, 1.0e-12)


def test_linear_state_residualizes_phenotypes_against_covariates() -> None:
    """Keep reusable phenotype residuals orthogonal to the covariate space."""
    fixture = build_linear_fixture()
    shared_state = regenie2_linear_state.build_multi_linear_state(
        covariate_matrix=jnp.asarray(fixture.covariate_matrix),
        phenotype_matrix=jnp.asarray(fixture.phenotype_matrix),
    )
    crossproduct = np.asarray(shared_state.phenotype_residual_matrix) @ fixture.covariate_matrix

    tests.numerical.assert_absolute_difference_less_than(crossproduct, np.zeros_like(crossproduct), 2.0e-5)
    assert float(np.asarray(shared_state.degrees_of_freedom)) == 6.0


@pytest.mark.parametrize(
    ("covariate_offset", "covariate_scale"),
    [
        (2_000.0, 0.125),
        (10_000.0, 1.0),
        (0.0, 2.0**-30),
        (2.0**-30, 2.0**-40),
        (2.0**30, 2.0**10),
    ],
)
def test_linear_covariate_affine_changes_preserve_statistics(
    covariate_offset: float,
    covariate_scale: float,
) -> None:
    """Preserve the design span across exactly representable shifts and scales."""
    fixture = build_linear_fixture()
    transformed_covariates = fixture.covariate_matrix.copy()
    transformed_covariates[:, 1] = covariate_offset + covariate_scale * transformed_covariates[:, 1]
    transformed_fixture = LinearFixture(
        covariate_matrix=transformed_covariates,
        phenotype_matrix=fixture.phenotype_matrix,
        loco_prediction_matrix=fixture.loco_prediction_matrix,
        genotype_matrix_by_variant=fixture.genotype_matrix_by_variant,
    )
    # The native boundary supplies float32; all transformations in this test
    # retain their information exactly at that boundary.
    np.testing.assert_array_equal(transformed_covariates.astype(np.float32).astype(np.float64), transformed_covariates)
    chromosome_state = build_linear_chromosome_state(transformed_fixture)
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    assert_linear_statistics_match_reference(observed, compute_linear_reference(fixture))
    assert_linear_statistics_match_reference(observed, compute_linear_reference(transformed_fixture))
    assert float(np.asarray(chromosome_state.degrees_of_freedom)) == 6.0
    assert chromosome_state.score_left_hand_matrix.dtype == jnp.float64


def test_linear_loco_covariate_components_enter_null_variance() -> None:
    """Retain LOCO covariate components in the null variance and remove them from the score numerator."""
    fixture = build_linear_fixture()
    baseline_fixture = LinearFixture(
        covariate_matrix=fixture.covariate_matrix,
        phenotype_matrix=np.round(fixture.phenotype_matrix * 8.0) / 8.0,
        loco_prediction_matrix=np.round(fixture.loco_prediction_matrix * 16.0) / 16.0,
        genotype_matrix_by_variant=fixture.genotype_matrix_by_variant,
    )
    loco_covariate_coefficients = np.asarray([[8_192.0, -4_096.0], [-16_384.0, 8_192.0]], dtype=np.float64)
    transformed_loco_predictions = baseline_fixture.loco_prediction_matrix + (
        loco_covariate_coefficients @ fixture.covariate_matrix.T
    )
    np.testing.assert_array_equal(
        transformed_loco_predictions.astype(np.float32).astype(np.float64),
        transformed_loco_predictions,
    )
    transformed_fixture = LinearFixture(
        covariate_matrix=baseline_fixture.covariate_matrix,
        phenotype_matrix=baseline_fixture.phenotype_matrix,
        loco_prediction_matrix=transformed_loco_predictions,
        genotype_matrix_by_variant=baseline_fixture.genotype_matrix_by_variant,
    )
    chromosome_state = build_linear_chromosome_state(transformed_fixture)
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )
    baseline_reference = compute_linear_reference(baseline_fixture)
    transformed_reference = compute_linear_reference(transformed_fixture)
    tests.numerical.assert_absolute_difference_less_than(
        observed.beta, baseline_reference.beta, LINEAR_BETA_ABSOLUTE_TOLERANCE
    )
    # Measure relative SE on this large-offset fixture within four float32 epsilons.
    tests.numerical.assert_absolute_difference_less_than(
        np.asarray(observed.standard_error) / transformed_reference.standard_error,
        np.ones_like(transformed_reference.standard_error),
        4 * float(np.finfo(np.float32).eps),
    )
    assert np.all(np.asarray(observed.standard_error) > baseline_reference.standard_error)
    tests.numerical.assert_absolute_difference_less_than(
        observed.chi_squared,
        transformed_reference.chi_squared,
        LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE,
    )


def test_linear_loco_preserves_near_zero_effect_sign() -> None:
    """Retain a weak negative effect and its allele-reversed positive counterpart."""
    # The centered genotype and trait are orthogonal. Only a tiny LOCO
    # component along the genotype contributes to the effect estimate.
    phenotype = np.tile([1.0, 1.0, -1.0, -1.0], 2)
    centered_genotype = np.tile([1.0, -1.0], 4)
    offset_scale = 2.0**-27
    fixture = LinearFixture(
        covariate_matrix=np.ones((8, 1)),
        phenotype_matrix=phenotype[None, :],
        loco_prediction_matrix=offset_scale * centered_genotype[None, :],
        genotype_matrix_by_variant=np.stack([1.0 + centered_genotype, 1.0 - centered_genotype]),
    )
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs(
        chromosome_state=build_linear_chromosome_state(fixture),
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=jnp.ones((2,), dtype=jnp.float32),
        genotype_imputed_dosage_square_sum=jnp.full((2,), 16.0, dtype=jnp.float32),
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-6,
        native_oriented_dosage=False,
    )

    expected_beta = offset_scale * math.sqrt(8.0 / 7.0) * np.asarray([[-1.0, 1.0]])
    np.testing.assert_array_equal(np.asarray(observed.correction_code), types.BinaryCorrectionCode.SCORE_SUCCESS.value)
    np.testing.assert_allclose(np.asarray(observed.beta), expected_beta, atol=0.0, rtol=1.0e-6)


def test_linear_phenotype_covariate_components_preserve_statistics() -> None:
    """Remove large phenotype covariate components before score work."""
    fixture = build_linear_fixture()
    baseline_fixture = LinearFixture(
        covariate_matrix=fixture.covariate_matrix,
        phenotype_matrix=np.round(fixture.phenotype_matrix * 8.0) / 8.0,
        loco_prediction_matrix=np.round(fixture.loco_prediction_matrix * 16.0) / 16.0,
        genotype_matrix_by_variant=fixture.genotype_matrix_by_variant,
    )
    phenotype_covariate_coefficients = np.asarray([[8_192.0, -4_096.0], [-16_384.0, 8_192.0]], dtype=np.float64)
    transformed_phenotypes = baseline_fixture.phenotype_matrix + (
        phenotype_covariate_coefficients @ fixture.covariate_matrix.T
    )
    np.testing.assert_array_equal(
        transformed_phenotypes.astype(np.float32).astype(np.float64),
        transformed_phenotypes,
    )
    transformed_fixture = LinearFixture(
        covariate_matrix=baseline_fixture.covariate_matrix,
        phenotype_matrix=transformed_phenotypes,
        loco_prediction_matrix=baseline_fixture.loco_prediction_matrix,
        genotype_matrix_by_variant=baseline_fixture.genotype_matrix_by_variant,
    )
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=build_linear_chromosome_state(transformed_fixture),
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    assert_linear_statistics_match_reference(observed, compute_linear_reference(baseline_fixture))
    assert_linear_statistics_match_reference(observed, compute_linear_reference(transformed_fixture))


def test_linear_nearly_collinear_full_rank_design_preserves_statistics() -> None:
    """Retain an independent direction near float32 input precision."""
    fixture = build_linear_fixture()
    independent_direction = np.tile(np.asarray([-1.0, 1.0]), 4)
    # Keep genotype residual variances well conditioned while making the
    # covariate parameterization nearly dependent.
    genotype_matrix_by_variant = fixture.genotype_matrix_by_variant[:2]
    transformed_covariates = np.column_stack(
        [fixture.covariate_matrix, fixture.covariate_matrix[:, 1] + (2.0**-22) * independent_direction],
    )
    np.testing.assert_array_equal(transformed_covariates.astype(np.float32).astype(np.float64), transformed_covariates)
    transformed_fixture = LinearFixture(
        covariate_matrix=transformed_covariates,
        phenotype_matrix=fixture.phenotype_matrix,
        loco_prediction_matrix=fixture.loco_prediction_matrix,
        genotype_matrix_by_variant=genotype_matrix_by_variant,
    )
    # This well-conditioned parameterization spans the same three directions.
    reference_fixture = LinearFixture(
        covariate_matrix=np.column_stack([fixture.covariate_matrix, independent_direction]),
        phenotype_matrix=fixture.phenotype_matrix,
        loco_prediction_matrix=fixture.loco_prediction_matrix,
        genotype_matrix_by_variant=genotype_matrix_by_variant,
    )
    chromosome_state = build_linear_chromosome_state(transformed_fixture)
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    assert_linear_statistics_match_reference(observed, compute_linear_reference(reference_fixture))
    assert float(np.asarray(chromosome_state.degrees_of_freedom)) == 5.0


@pytest.mark.parametrize(
    "covariate_matrix",
    [
        np.column_stack([np.ones(8), np.zeros(8)]),
        np.column_stack([np.ones(8), np.ones(8)]),
        np.column_stack([np.ones(8), np.arange(8), 10_000.0 + np.arange(8) * 2.0]),
    ],
    ids=["zero-column", "duplicate-intercept", "dependent-covariates"],
)
def test_linear_rank_deficient_design_is_rejected(covariate_matrix: npt.NDArray[np.float64]) -> None:
    """Reject dependent designs instead of projecting QR completion directions."""
    fixture = build_linear_fixture()

    with pytest.raises(ValueError, match="full column rank"):
        regenie2_linear_state.build_multi_linear_state(
            covariate_matrix=jnp.asarray(covariate_matrix, dtype=jnp.float32),
            phenotype_matrix=jnp.asarray(fixture.phenotype_matrix, dtype=jnp.float32),
        )


def test_linear_design_requires_positive_residual_degrees_of_freedom() -> None:
    """Reject a saturated design before building any residual statistics."""
    with pytest.raises(ValueError, match="positive residual degrees of freedom"):
        regenie2_linear_state.build_multi_linear_state(
            covariate_matrix=jnp.eye(3, dtype=jnp.float32),
            phenotype_matrix=jnp.ones((1, 3), dtype=jnp.float32),
        )


def test_linear_projection_without_intercept_preserves_column_span() -> None:
    """Leave means intact when there is no leading intercept to absorb them."""
    fixture = build_linear_fixture()
    covariate_matrix = fixture.covariate_matrix[:, 1:]
    shared_state = regenie2_linear_state.build_multi_linear_state(
        covariate_matrix=jnp.asarray(covariate_matrix, dtype=jnp.float32),
        phenotype_matrix=jnp.asarray(fixture.phenotype_matrix, dtype=jnp.float32),
    )
    reference_coefficients = np.linalg.lstsq(covariate_matrix, fixture.phenotype_matrix.T, rcond=None)[0]
    expected_residuals = fixture.phenotype_matrix - (covariate_matrix @ reference_coefficients).T

    tests.numerical.assert_absolute_difference_less_than(
        shared_state.phenotype_residual_matrix,
        expected_residuals,
        2.0e-7,
    )
    assert float(np.asarray(shared_state.degrees_of_freedom)) == 7.0


@pytest.mark.parametrize("covariate_coefficients", [[1.0, 0.0], [0.0, 1.0], [3.0, 2.0]])
def test_linear_phenotype_in_covariate_span_has_invalid_statistics(covariate_coefficients: list[float]) -> None:
    """Discard projection roundoff when phenotype residual variance is zero."""
    fixture = build_linear_fixture()
    zero_variance_fixture = LinearFixture(
        covariate_matrix=fixture.covariate_matrix,
        phenotype_matrix=(fixture.covariate_matrix @ np.asarray(covariate_coefficients))[None, :],
        loco_prediction_matrix=np.zeros((1, fixture.covariate_matrix.shape[0]), dtype=np.float64),
        genotype_matrix_by_variant=fixture.genotype_matrix_by_variant,
    )
    chromosome_state = build_linear_chromosome_state(zero_variance_fixture)
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    np.testing.assert_allclose(np.asarray(chromosome_state.adjusted_residual_sum_squares), np.zeros(1))
    np.testing.assert_allclose(np.asarray(observed.beta), np.zeros((1, fixture.genotype_matrix_by_variant.shape[0])))
    np.testing.assert_array_equal(np.asarray(observed.correction_code), types.BinaryCorrectionCode.SCORE_FAILED.value)
    for values in (observed.standard_error, observed.chi_squared, observed.log10_p_value):
        assert bool(np.all(np.isnan(np.asarray(values))))


def test_linear_loco_explaining_residual_has_invalid_statistics() -> None:
    """An exact match between standardized phenotype residual and upstream LOCO leaves zero variance."""
    fixture = build_linear_fixture()
    covariates = np.asarray([[1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [1.0, -1.0]])
    predictions = np.asarray([[1.0, -1.0, 0.0, 0.0]])
    zero_variance_fixture = LinearFixture(
        covariate_matrix=covariates,
        phenotype_matrix=4.0 * predictions,
        loco_prediction_matrix=predictions,
        genotype_matrix_by_variant=fixture.genotype_matrix_by_variant[:, :4],
    )
    chromosome_state = build_linear_chromosome_state(zero_variance_fixture)
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(zero_variance_fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    np.testing.assert_allclose(np.asarray(chromosome_state.adjusted_residual_sum_squares), np.zeros(1))
    assert bool(np.all(np.isnan(np.asarray(observed.chi_squared))))
    np.testing.assert_array_equal(np.asarray(observed.correction_code), types.BinaryCorrectionCode.SCORE_FAILED.value)


@pytest.mark.parametrize(
    ("phenotype_offset", "phenotype_scale"),
    [(0.0, 2.0**-40), (1.0, 2.0**-22), (2.0**16, 2.0**-7)],
)
def test_linear_small_residual_scale_retains_valid_statistics(
    phenotype_offset: float,
    phenotype_scale: float,
) -> None:
    """Keep small true variation when it is resolved relative to the source scale."""
    fixture = build_linear_fixture()
    phenotype_matrix = phenotype_offset + phenotype_scale * np.asarray(
        [[1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0]],
    )
    np.testing.assert_array_equal(phenotype_matrix.astype(np.float32).astype(np.float64), phenotype_matrix)
    small_variance_fixture = LinearFixture(
        covariate_matrix=fixture.covariate_matrix,
        phenotype_matrix=phenotype_matrix,
        loco_prediction_matrix=np.zeros_like(phenotype_matrix),
        genotype_matrix_by_variant=fixture.genotype_matrix_by_variant,
    )
    chromosome_state = build_linear_chromosome_state(small_variance_fixture)
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    assert bool(np.all(np.asarray(chromosome_state.adjusted_residual_sum_squares) > 0.0))
    assert_linear_statistics_match_reference(observed, compute_linear_reference(small_variance_fixture))


@pytest.mark.parametrize("maximum_tile_dosages", [regenie2_linear_score.MAXIMUM_TILE_DOSAGES, 16])
def test_linear_chunk_matches_independent_numpy_reference(
    monkeypatch: pytest.MonkeyPatch, maximum_tile_dosages: int
) -> None:
    """Validate beta, uncertainty, chi-square, and tail probability together."""
    # A two-row tile leaves just the final variant of this three-row input.
    monkeypatch.setattr(regenie2_linear_score, "MAXIMUM_TILE_DOSAGES", maximum_tile_dosages)
    fixture = build_linear_fixture()
    chromosome_state = build_linear_chromosome_state(fixture)
    reference = compute_linear_reference(fixture)

    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    tests.numerical.assert_absolute_difference_less_than(
        observed.beta,
        reference.beta,
        LINEAR_BETA_ABSOLUTE_TOLERANCE,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.standard_error,
        reference.standard_error,
        LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.chi_squared,
        reference.chi_squared,
        LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.log10_p_value,
        reference.log10_p_value,
        LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE,
    )
    np.testing.assert_array_equal(np.asarray(observed.correction_code), types.BinaryCorrectionCode.SCORE_SUCCESS.value)


def test_linear_scaled_traits_share_their_standardized_loco_predictions() -> None:
    """Changing phenotype units scales effect and SE, while preserving both test statistics."""
    fixture = build_linear_fixture()
    scales = np.asarray([[4.0], [0.125]])
    converted = LinearFixture(
        covariate_matrix=fixture.covariate_matrix,
        phenotype_matrix=fixture.phenotype_matrix * scales,
        loco_prediction_matrix=fixture.loco_prediction_matrix,
        genotype_matrix_by_variant=fixture.genotype_matrix_by_variant,
    )
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=build_linear_chromosome_state(converted),
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )
    reference = compute_linear_reference(fixture)
    tests.numerical.assert_absolute_difference_less_than(
        np.asarray(observed.beta) / scales, reference.beta, LINEAR_BETA_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        np.asarray(observed.standard_error) / scales, reference.standard_error, LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.chi_squared, reference.chi_squared, LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.log10_p_value, reference.log10_p_value, LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE
    )


def test_linear_native_statistics_path_uses_unshifted_supplied_moments() -> None:
    """Reuse native square sums only when allele orientation leaves them valid."""
    fixture = build_linear_fixture()
    chromosome_state = build_linear_chromosome_state(fixture)
    direct_genotype_means = np.mean(fixture.genotype_matrix_by_variant, axis=1)
    direct_genotype_square_sums = np.sum(fixture.genotype_matrix_by_variant**2, axis=1)
    native_genotype_means = direct_genotype_means + np.asarray([0.03, -0.02, 0.04], dtype=np.float64)
    native_genotype_square_sums = direct_genotype_square_sums + np.asarray(
        [0.75, 1.25, 0.50],
        dtype=np.float64,
    )
    reference = compute_linear_reference_with_genotype_statistics(
        fixture=fixture,
        genotype_means=native_genotype_means,
        imputed_dosage_square_sum=native_genotype_square_sums,
    )

    direct = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )
    summarized = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant),
        native_genotype_mean=jnp.asarray(native_genotype_means),
        genotype_imputed_dosage_square_sum=jnp.asarray(native_genotype_square_sums),
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    assert float(np.max(np.abs(np.asarray(summarized.beta) - np.asarray(direct.beta)))) > 1.0e-3
    tests.numerical.assert_absolute_difference_less_than(
        summarized.beta,
        reference.beta,
        LINEAR_BETA_ABSOLUTE_TOLERANCE,
    )
    tests.numerical.assert_absolute_difference_less_than(
        summarized.standard_error,
        reference.standard_error,
        LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE,
    )
    tests.numerical.assert_absolute_difference_less_than(
        summarized.chi_squared,
        reference.chi_squared,
        LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE,
    )
    tests.numerical.assert_absolute_difference_less_than(
        summarized.log10_p_value,
        reference.log10_p_value,
        LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE,
    )


@pytest.mark.parametrize("encoding", ["packed8", "dosage", "dyadic"])
def test_linear_preserves_variance_after_subtracting_large_projection(encoding: str) -> None:
    """Keep the residual variance of an almost collinear dosage in the JIT."""
    sample_count = 98_304
    covariate = np.tile([-1.0, 1.0], sample_count // 2)
    phenotype = np.tile([1.0, 1.0, -1.0, -1.0], sample_count // 4)
    # In packed8 units the intercept and covariate absorb 223 + 85 * x.
    # The remaining dosage is exactly y / 255 and the null has N - 2 degrees
    # of freedom. Rounding just the raw second moment disrupts that identity.
    numerators = 223 + 85 * covariate + phenotype
    # The dyadic case is exactly representable in float32. Its much smaller
    # residual also exposes cancellation between two float64 sums of squares.
    dosages = 7 / 8 + 3 / 8 * covariate + 17 / 16_384 * phenotype if encoding == "dyadic" else numerators / 255
    fixture = LinearFixture(
        covariate_matrix=np.column_stack([np.ones(sample_count), covariate]),
        phenotype_matrix=phenotype[None, :],
        loco_prediction_matrix=np.zeros((1, sample_count)),
        genotype_matrix_by_variant=dosages[None, :],
    )
    chromosome_state = build_linear_chromosome_state(fixture)
    means = jnp.asarray([np.mean(dosages)], dtype=jnp.float32)
    squares = jnp.asarray([np.sum(dosages**2)], dtype=jnp.float32)
    if encoding == "packed8":
        complement = (510 - numerators).astype(np.int32)
        pairs = np.stack([complement // 2, complement % 2], axis=-1)
        observed = regenie2_linear_score.compute_multi_linear_chunk_packed8_donating_inputs(
            chromosome_state=chromosome_state,
            packed_probability_pairs_by_variant=jnp.asarray(pairs[None, :, :], dtype=jnp.uint8),
            native_genotype_mean=means,
            genotype_imputed_dosage_square_sum=squares,
            linear_minimum_variance=1.0e-8,
            linear_relative_variance_tolerance=1.0e-6,
        )
    else:
        observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs(
            chromosome_state=chromosome_state,
            genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
            native_genotype_mean=means,
            genotype_imputed_dosage_square_sum=squares,
            linear_minimum_variance=1.0e-8,
            linear_relative_variance_tolerance=1.0e-6,
            native_oriented_dosage=False,
        )

    np.testing.assert_array_equal(np.asarray(observed.correction_code), types.BinaryCorrectionCode.SCORE_SUCCESS.value)
    tests.numerical.assert_absolute_difference_less_than(
        observed.chi_squared[0, 0], sample_count - 2, LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE
    )
    if encoding == "dyadic":
        assert float(observed.beta[0, 0]) == np.float32(16_384 / 17)


def test_linear_large_cohort_rare_alleles_match_float64_reference() -> None:
    """Preserve rare-allele variance through dense, native, and packed8 paths."""
    sample_count = 500_000
    carrier_count = 5
    phenotype_matrix = np.tile(np.asarray([-1.0, 1.0]), sample_count // 2)[None, :]
    phenotype_matrix[:, :carrier_count] = 4.0
    genotype_matrix_by_variant = np.zeros((2, sample_count), dtype=np.float64)
    genotype_matrix_by_variant[0, :] = 2.0
    genotype_matrix_by_variant[:, :carrier_count] = 1.0
    fixture = LinearFixture(
        covariate_matrix=np.ones((sample_count, 1), dtype=np.float64),
        phenotype_matrix=phenotype_matrix,
        loco_prediction_matrix=np.zeros_like(phenotype_matrix),
        genotype_matrix_by_variant=genotype_matrix_by_variant,
    )
    chromosome_state = build_linear_chromosome_state(fixture)
    reference = compute_linear_reference(fixture)
    # Match the native packed8 summary boundary: exact integer accumulation,
    # float32 conversion, multiplication by the float32 scale reciprocal,
    # then mean calculation. Reconstructing shifted squares gives 4.75, not 5.
    probability_scale = np.float32(255.0)
    raw_dosages = (genotype_matrix_by_variant * probability_scale).astype(np.int64)
    native_genotype_means = (
        np.sum(raw_dosages, axis=1).astype(np.float32)
        * (np.float32(1.0) / probability_scale)
        / np.float32(sample_count)
    )
    native_genotype_square_sums = np.sum(raw_dosages**2, axis=1).astype(np.float32) * (
        np.float32(1.0) / (probability_scale * probability_scale)
    )
    packed_probabilities = np.zeros((2, sample_count, 2), dtype=np.uint8)
    packed_probabilities[1, :, 0] = 255
    packed_probabilities[:, :carrier_count, 0] = 0
    packed_probabilities[:, :carrier_count, 1] = 255

    for use_native_statistics in (False, True):
        decoded_result = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs(
            chromosome_state=chromosome_state,
            genotype_matrix_by_variant=jnp.asarray(genotype_matrix_by_variant, dtype=jnp.float32),
            native_genotype_mean=jnp.asarray(native_genotype_means) if use_native_statistics else None,
            genotype_imputed_dosage_square_sum=(
                jnp.asarray(native_genotype_square_sums) if use_native_statistics else None
            ),
            linear_minimum_variance=1.0e-8,
            linear_relative_variance_tolerance=1.0e-7,
            native_oriented_dosage=False,
        )
        packed_result = regenie2_linear_score.compute_multi_linear_chunk_packed8_donating_inputs(
            chromosome_state=chromosome_state,
            packed_probability_pairs_by_variant=jnp.asarray(packed_probabilities),
            native_genotype_mean=jnp.asarray(native_genotype_means) if use_native_statistics else None,
            genotype_imputed_dosage_square_sum=(
                jnp.asarray(native_genotype_square_sums) if use_native_statistics else None
            ),
            linear_minimum_variance=1.0e-8,
            linear_relative_variance_tolerance=1.0e-7,
        )
        for observed in (decoded_result, packed_result):
            np.testing.assert_array_equal(
                np.asarray(observed.correction_code),
                types.BinaryCorrectionCode.SCORE_SUCCESS.value,
            )
            tests.numerical.assert_absolute_difference_less_than(observed.beta, reference.beta, 2.0e-5)
            tests.numerical.assert_absolute_difference_less_than(
                observed.standard_error,
                reference.standard_error,
                2.0e-6,
            )
            tests.numerical.assert_absolute_difference_less_than(observed.chi_squared, reference.chi_squared, 4.0e-4)
            tests.numerical.assert_absolute_difference_less_than(
                observed.log10_p_value,
                reference.log10_p_value,
                1.0e-4,
            )


@pytest.mark.parametrize("constant_dosage", [0.5, 1.0])
def test_linear_monomorphic_variant_produces_invalid_statistics(constant_dosage: float) -> None:
    """Reject an intercept multiple even below the float32 roundoff scale."""
    fixture = build_linear_fixture()
    chromosome_state = build_linear_chromosome_state(fixture)
    # For eight dosages of 0.5 the true sum of squares is 2, while squaring
    # the float32 projection coordinate sqrt(2) gives 1.9999998807907104.
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.full((1, fixture.covariate_matrix.shape[0]), constant_dosage, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-8,
        native_oriented_dosage=False,
    )

    np.testing.assert_array_equal(np.asarray(observed.correction_code), types.BinaryCorrectionCode.SCORE_FAILED.value)
    for values in (observed.beta, observed.standard_error, observed.chi_squared, observed.log10_p_value):
        assert bool(np.all(np.isnan(np.asarray(values))))


def test_linear_constant_dosages_fail_without_losing_singletons() -> None:
    """Compare dosage values even when distinct packed pairs encode the same fraction."""
    fixture = build_linear_fixture()
    chromosome_state = build_linear_chromosome_state(fixture)
    packed_probabilities = jnp.asarray(
        [
            [[192, 0], [176, 32]] * 4,
            [[63, 0], [47, 32]] * 4,
            [[127, 1], [126, 3]] * 4,
            [[255, 0]] * 7 + [[0, 255]],
            [[0, 0]] * 7 + [[0, 255]],
        ],
        dtype=jnp.uint8,
    )
    decoded_genotypes = genotype.decode_packed8_probability_pairs_to_variant_major_dosage(packed_probabilities)
    decoded_result = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=decoded_genotypes,
        native_genotype_mean=jnp.mean(decoded_genotypes, axis=1),
        genotype_imputed_dosage_square_sum=jnp.sum(jnp.square(decoded_genotypes), axis=1),
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )
    packed_result = regenie2_linear_score.compute_multi_linear_chunk_packed8_donating_inputs(
        chromosome_state=chromosome_state,
        packed_probability_pairs_by_variant=packed_probabilities,
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
    )

    success = types.BinaryCorrectionCode.SCORE_SUCCESS.value
    failed = types.BinaryCorrectionCode.SCORE_FAILED.value
    expected = np.asarray([[failed] * 3 + [success] * 2] * 2, dtype=np.uint8)
    for observed in (decoded_result, packed_result):
        np.testing.assert_array_equal(np.asarray(observed.correction_code), expected, strict=True)
        for values in (observed.beta, observed.standard_error, observed.chi_squared, observed.log10_p_value):
            np.testing.assert_array_equal(np.isnan(np.asarray(values)), expected == failed)


def test_linear_rejects_nonconstant_dosages_in_covariate_span() -> None:
    """Reject an affine covariate and a linear combination without losing a valid neighbor."""
    first_covariate = np.tile([-1.0, 1.0], 8)
    second_covariate = np.tile([-1.0, -1.0, 1.0, 1.0], 4)
    phenotype = first_covariate * second_covariate
    fixture = LinearFixture(
        covariate_matrix=np.column_stack([np.ones(16), first_covariate, second_covariate]),
        phenotype_matrix=phenotype[None, :],
        loco_prediction_matrix=np.zeros((1, 16), dtype=np.float64),
        genotype_matrix_by_variant=np.stack(
            [1.0 + first_covariate, 1.0 + 0.5 * (first_covariate + second_covariate), 1.0 + phenotype],
        ),
    )
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=build_linear_chromosome_state(fixture),
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-6,
        native_oriented_dosage=False,
    )

    # The three covariates are orthogonal with norm 4. The final genotype
    # residual equals the phenotype and has 16 - 3 null degrees of freedom.
    failed = types.BinaryCorrectionCode.SCORE_FAILED.value
    success = types.BinaryCorrectionCode.SCORE_SUCCESS.value
    np.testing.assert_array_equal(np.asarray(observed.correction_code), [[failed, failed, success]])
    np.testing.assert_allclose(np.asarray(observed.beta), [[np.nan, np.nan, 1.0]], equal_nan=True, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(observed.chi_squared), [[np.nan, np.nan, 13.0]], equal_nan=True, atol=1.0e-6)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(("variant_count", "include_control"), [(1, False), (1, True), (400, True)])
def test_linear_large_cohort_preserves_collinearity_and_positive_control(
    variant_count: int,
    *,
    include_control: bool,
    packed: bool,
) -> None:
    """Require exact degeneracy decisions and accurate scores in narrow and tiled JITs."""
    sample_count = 98_304
    covariate = np.tile(np.asarray([-1.0, 1.0], dtype=np.float32), sample_count // 2)
    phenotype = np.tile(np.asarray([1.0, 1.0, -1.0, -1.0], dtype=np.float32), sample_count // 4)
    shared_state = regenie2_linear_state.build_multi_linear_state(
        covariate_matrix=jnp.asarray(np.column_stack([np.ones_like(covariate), covariate])),
        phenotype_matrix=jnp.asarray(phenotype[None, :]),
    )
    chromosome_state = regenie2_linear_state.build_multi_linear_chromosome_state(
        state=shared_state,
        loco_prediction_matrix=jnp.zeros((1, sample_count), dtype=jnp.float32),
    )
    # Every row contains half zeros and half twos. The final control is
    # orthogonal to the alternating covariate and residualizes to the trait.
    means = jnp.ones((variant_count,), dtype=jnp.float32)
    squares = jnp.full((variant_count,), 2 * sample_count, dtype=jnp.float32)
    if packed:
        probabilities = np.zeros((variant_count, sample_count, 2), dtype=np.uint8)
        probabilities[:, :, 0] = np.where(covariate < 0, 255, 0)
        if include_control:
            probabilities[-1, :, 0] = np.where(phenotype < 0, 255, 0)
        observed = regenie2_linear_score.compute_multi_linear_chunk_packed8_donating_inputs(
            chromosome_state=chromosome_state,
            packed_probability_pairs_by_variant=jnp.asarray(probabilities),
            native_genotype_mean=means,
            genotype_imputed_dosage_square_sum=squares,
            linear_minimum_variance=1.0e-8,
            linear_relative_variance_tolerance=1.0e-6,
        )
    else:
        dosages = np.empty((variant_count, sample_count), dtype=np.float32)
        dosages[:] = 1.0 + covariate
        if include_control:
            dosages[-1] = 1.0 + phenotype
        observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs(
            chromosome_state=chromosome_state,
            genotype_matrix_by_variant=jnp.asarray(dosages),
            native_genotype_mean=means,
            genotype_imputed_dosage_square_sum=squares,
            linear_minimum_variance=1.0e-8,
            linear_relative_variance_tolerance=1.0e-6,
            native_oriented_dosage=False,
        )

    expected_codes = np.full((1, variant_count), types.BinaryCorrectionCode.SCORE_FAILED.value, dtype=np.uint8)
    if include_control:
        expected_codes[0, -1] = types.BinaryCorrectionCode.SCORE_SUCCESS.value
    np.testing.assert_array_equal(np.asarray(observed.correction_code), expected_codes, strict=True)
    failed = expected_codes == types.BinaryCorrectionCode.SCORE_FAILED.value
    assert observed.beta.dtype == observed.standard_error.dtype == jnp.float32
    assert observed.chi_squared.dtype == observed.log10_p_value.dtype == jnp.float64
    for statistic in (observed.beta, observed.standard_error, observed.chi_squared, observed.log10_p_value):
        np.testing.assert_array_equal(np.isnan(np.asarray(statistic)), failed)
    if include_control:
        degrees_of_freedom = sample_count - 2
        tests.numerical.assert_absolute_difference_less_than(observed.beta[0, -1], 1.0, LINEAR_BETA_ABSOLUTE_TOLERANCE)
        tests.numerical.assert_absolute_difference_less_than(
            observed.standard_error[0, -1],
            1.0 / math.sqrt(degrees_of_freedom),
            LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE,
        )
        tests.numerical.assert_absolute_difference_less_than(
            observed.chi_squared[0, -1], degrees_of_freedom, LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE
        )
        # Direct erfc underflows here. The normal Mills bounds bracket the
        # exact -log10(P) within 5e-6, well inside a single float32 step.
        lower_bound = (degrees_of_freedom + math.log(math.pi * degrees_of_freedom / 2)) / (2 * math.log(10))
        upper_bound = lower_bound + math.log10(1 + 1 / degrees_of_freedom)
        assert np.float32(lower_bound) == np.float32(upper_bound)
        observed_tail = float(observed.log10_p_value[0, -1])
        assert np.float32(observed_tail) == np.float32(lower_bound)
        tests.numerical.assert_absolute_difference_less_than(
            observed_tail, (lower_bound + upper_bound) / 2, LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE
        )


@pytest.mark.parametrize("constant_dosage", [0.5, 1.5, 2.0])
def test_linear_constant_dosage_without_intercept_remains_estimable(constant_dosage: float) -> None:
    """A constant vector is orthogonal to a centered, intercept-free design."""
    fixture = LinearFixture(
        covariate_matrix=np.asarray([[-1.0], [1.0], [-1.0], [1.0]]),
        phenotype_matrix=np.asarray([[1.0, 1.0, 3.0, 3.0]]),
        loco_prediction_matrix=np.zeros((1, 4), dtype=np.float64),
        genotype_matrix_by_variant=np.full((1, 4), constant_dosage),
    )
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=build_linear_chromosome_state(fixture),
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    assert_linear_statistics_match_reference(observed, compute_linear_reference(fixture))
    np.testing.assert_allclose(np.asarray(observed.beta), [[2.0 / constant_dosage]], atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(observed.chi_squared), [[2.4]], atol=1.0e-6)
    np.testing.assert_array_equal(np.asarray(observed.correction_code), types.BinaryCorrectionCode.SCORE_SUCCESS.value)


def test_linear_native_orientation_without_intercept_recovers_alternate_dosages() -> None:
    """An intercept-free projection must restore the ALT offset on flipped rows."""
    fixture = LinearFixture(
        covariate_matrix=np.asarray([[-1.0], [1.0], [-1.0], [1.0]]),
        phenotype_matrix=np.asarray([[1.0, 1.0, 3.0, 3.0]]),
        loco_prediction_matrix=np.zeros((1, 4), dtype=np.float64),
        genotype_matrix_by_variant=np.asarray([[1.5, 1.5, 2.0, 2.0], [0.5, 0.5, 0.0, 0.0]]),
    )
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=build_linear_chromosome_state(fixture),
        genotype_matrix_by_variant=jnp.asarray([[0.5, 0.5, 0.0, 0.0]] * 2, dtype=jnp.float64),
        native_genotype_mean=jnp.asarray([1.75, 0.25], dtype=jnp.float32),
        native_oriented_dosage=True,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
    )

    assert_linear_statistics_match_reference(observed, compute_linear_reference(fixture))


def test_linear_status_is_local_to_each_trait_and_variant() -> None:
    """Distinguish zero score, absent variance and float32 overflow in one chunk."""
    phenotype = np.asarray([-1.0, 1.0] * 4)
    phenotype_matrix = np.stack([phenotype, np.zeros_like(phenotype), 3.0e18 * phenotype])
    fixture = LinearFixture(
        covariate_matrix=np.ones((8, 1), dtype=np.float64),
        phenotype_matrix=phenotype_matrix,
        loco_prediction_matrix=np.zeros_like(phenotype_matrix),
        genotype_matrix_by_variant=np.asarray([[0.0, 0.0, 2.0, 2.0] * 2, [0.0] * 8, [0.0, 2.0] * 4]),
    )
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=build_linear_chromosome_state(fixture),
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    # The first genotype is orthogonal to the first trait. For the final
    # pair the covariance is 2.4e19 and its square exceeds float32 range.
    success = types.BinaryCorrectionCode.SCORE_SUCCESS.value
    failed = types.BinaryCorrectionCode.SCORE_FAILED.value
    expected = np.asarray([[success, failed, success], [failed] * 3, [success, failed, failed]], dtype=np.uint8)
    np.testing.assert_array_equal(np.asarray(observed.correction_code), expected, strict=True)
    np.testing.assert_allclose(np.asarray(observed.chi_squared)[0, [0, 2]], [0.0, 7.0], atol=1.0e-6)
    for values in (observed.standard_error, observed.chi_squared, observed.log10_p_value):
        np.testing.assert_array_equal(np.isnan(np.asarray(values)), expected == failed)


def test_linear_keeps_float32_overflow_policy_for_float64_chi_squared() -> None:
    """Isolate score overflow from covariance and standard error validity."""
    phenotype = np.asarray([[-1.0, 1.0] * 4] * 2)
    fixture = LinearFixture(
        covariate_matrix=np.ones((8, 1), dtype=np.float64),
        phenotype_matrix=phenotype,
        loco_prediction_matrix=np.zeros_like(phenotype),
        genotype_matrix_by_variant=np.asarray([[0.0, 2.0] * 4]),
    )
    # Artificially vary the null norm alone. The same covariance of eight
    # gives CHISQ of 8e37 (representable) or 8e38 (outside float32).
    chromosome_state = dataclasses.replace(
        build_linear_chromosome_state(fixture),
        adjusted_residual_sum_squares=jnp.asarray([7.0e-37, 7.0e-38], dtype=jnp.float64),
    )
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant),
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=False,
    )

    assert np.all(np.asarray(observed.beta) == 1.0)
    assert observed.correction_code[0, 0] == types.BinaryCorrectionCode.SCORE_SUCCESS.value
    assert observed.correction_code[1, 0] == types.BinaryCorrectionCode.SCORE_FAILED.value
    for values in (observed.standard_error, observed.chi_squared, observed.log10_p_value):
        assert np.isfinite(float(values[0, 0]))
        assert np.isnan(float(values[1, 0]))


def test_linear_integer_dosage_steps_straddle_both_significance_thresholds() -> None:
    """Keep adjacent 32-bit BGEN codes distinguishable for both allele orders."""
    # Four orthogonal factorial contrasts and two controls leave 256 residual
    # degrees of freedom. LOCO raises the null mean square from 1 to 17/16.
    contrasts = np.tile(np.arange(16), 16)[:, None] & np.asarray([1, 2, 4, 8])
    covariate, trait, prediction, background = np.pad(np.where(contrasts, 1, -1), ((0, 2), (0, 0))).T
    covariate[-2:] = [-1, 1]
    amplitude = 2**29
    null_variance = 17 / 16
    levels = []
    for quantile in (3.841458820694124, 29.71678548976306):
        lower = math.floor(amplitude * math.sqrt(quantile * null_variance / (256 - quantile * null_variance)))
        levels.extend([lower, lower + 1])
    signal = np.asarray(levels)
    codes = 3 * 2**30 + amplitude * (covariate + background) + signal[:, None] * trait
    # The native reader supplies the same physical minor dosage in either
    # orientation, along with the original ALT mean to select the sign.
    dosages = np.tile(codes / (2**32 - 1), (2, 1))
    means = np.mean(dosages, axis=1)
    means[4:] = 2.0 - means[4:]
    fixture = LinearFixture(
        covariate_matrix=np.column_stack([np.ones_like(covariate), covariate]).astype(np.float64),
        phenotype_matrix=np.asarray([7 + 2 * covariate + trait], dtype=np.float64),
        loco_prediction_matrix=np.asarray([0.25 * prediction]),
        genotype_matrix_by_variant=dosages,
    )
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs(
        chromosome_state=build_linear_chromosome_state(fixture),
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant),
        native_genotype_mean=jnp.asarray(means, dtype=jnp.float32),
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
        native_oriented_dosage=True,
    )

    # Orthogonality cancels the common BGEN denominator exactly.
    expected_chi_squared = 256.0 * signal**2 / (amplitude**2 + signal**2) / null_variance
    expected_log10_p_value = compute_negative_log10_chi_square_probability(expected_chi_squared)
    thresholds = -np.log10([0.05, 0.05, 5.0e-8, 5.0e-8])
    decisions = [False, True, False, True]
    np.testing.assert_array_equal(expected_log10_p_value > thresholds, decisions)
    assert np.all(expected_log10_p_value.astype(np.float32) > thresholds)
    np.testing.assert_array_equal(np.asarray(observed.correction_code), types.BinaryCorrectionCode.SCORE_SUCCESS.value)
    assert observed.chi_squared.dtype == observed.log10_p_value.dtype == jnp.float64
    assert np.all(np.asarray(observed.beta)[0, :4] > 0.0)
    assert np.all(np.asarray(observed.beta)[0, 4:] < 0.0)
    for start in (0, 4):
        chi_squared = np.asarray(observed.chi_squared)[0, start : start + 4]
        log10_p_value = np.asarray(observed.log10_p_value)[0, start : start + 4]
        np.testing.assert_array_equal(log10_p_value > thresholds, decisions)
        tests.numerical.assert_absolute_difference_less_than(chi_squared, expected_chi_squared, 1.0e-10)
        tests.numerical.assert_absolute_difference_less_than(log10_p_value, expected_log10_p_value, 2.5e-11)


def test_linear_packed8_path_matches_explicit_decode() -> None:
    """Match both delivery paths to a well-conditioned independent oracle."""
    fixture = build_linear_fixture()
    chromosome_state = build_linear_chromosome_state(fixture)
    packed_probabilities = jnp.asarray(
        [
            [[255, 0], [0, 0], [255, 0], [0, 0], [255, 0], [0, 0], [255, 0], [0, 0]],
            [[255, 0], [0, 255], [0, 0], [255, 0], [0, 0], [0, 255], [255, 0], [0, 0]],
        ],
        dtype=jnp.uint8,
    )
    decoded_genotypes = genotype.decode_packed8_probability_pairs_to_variant_major_dosage(packed_probabilities)
    decoded_fixture = LinearFixture(
        covariate_matrix=fixture.covariate_matrix,
        phenotype_matrix=fixture.phenotype_matrix,
        loco_prediction_matrix=fixture.loco_prediction_matrix,
        genotype_matrix_by_variant=np.asarray(decoded_genotypes, dtype=np.float64),
    )
    reference = compute_linear_reference(decoded_fixture)

    packed_result = regenie2_linear_score.compute_multi_linear_chunk_packed8_donating_inputs(
        chromosome_state=chromosome_state,
        packed_probability_pairs_by_variant=packed_probabilities,
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-6,
    )
    decoded_result = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=decoded_genotypes,
        native_genotype_mean=None,
        genotype_imputed_dosage_square_sum=None,
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-6,
        native_oriented_dosage=False,
    )

    for result in (packed_result, decoded_result):
        np.testing.assert_array_equal(
            np.asarray(result.correction_code),
            types.BinaryCorrectionCode.SCORE_SUCCESS.value,
        )
    result_fields = (
        (packed_result.beta, decoded_result.beta, reference.beta, LINEAR_BETA_ABSOLUTE_TOLERANCE),
        (
            packed_result.standard_error,
            decoded_result.standard_error,
            reference.standard_error,
            LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE,
        ),
        (
            packed_result.chi_squared,
            decoded_result.chi_squared,
            reference.chi_squared,
            LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE,
        ),
        (
            packed_result.log10_p_value,
            decoded_result.log10_p_value,
            reference.log10_p_value,
            LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE,
        ),
    )
    for packed_values, decoded_values, reference_values, tolerance in result_fields:
        tests.numerical.assert_absolute_difference_less_than(packed_values, reference_values, tolerance)
        tests.numerical.assert_absolute_difference_less_than(decoded_values, reference_values, tolerance)
