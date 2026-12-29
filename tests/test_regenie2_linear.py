"""Correctness tests for shared and quantitative REGENIE kernels."""

from __future__ import annotations

import decimal
import fractions
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

import tests.numerical
from g.compute.common import genotype, linalg, pvalue
from g.compute.regenie2_linear import score as regenie2_linear_score
from g.compute.regenie2_linear import state as regenie2_linear_state

# Ordinary cases use a float64 oracle. The extreme offset case uses rational
# projections and decimal roots because a float64 norm can miss the bound.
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
    adjusted_residual_sum_squares: npt.NDArray[np.float64]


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
        adjusted_residual_sum_squares=adjusted_residual_sum_squares,
    )


def build_linear_chromosome_state(
    fixture: LinearFixture,
) -> regenie2_linear_state.Regenie2MultiLinearChromosomeState:
    """Build the production state for the deterministic fixture."""
    shared_state = regenie2_linear_state.build_multi_linear_state(
        covariate_matrix=jnp.asarray(fixture.covariate_matrix, dtype=jnp.float64),
        phenotype_matrix=jnp.asarray(fixture.phenotype_matrix, dtype=jnp.float64),
    )
    return regenie2_linear_state.build_multi_linear_chromosome_state(
        state=shared_state,
        loco_prediction_matrix=jnp.asarray(fixture.loco_prediction_matrix, dtype=jnp.float64),
    )


def score_linear_dosages(
    chromosome_state: regenie2_linear_state.Regenie2MultiLinearChromosomeState,
    genotype_matrix_by_variant: npt.NDArray[np.float64],
) -> regenie2_linear_score.Regenie2MultiLinearChunkResult:
    """Supply the same float64 dosage moments as the native reader for complete rows."""
    return regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(genotype_matrix_by_variant, dtype=jnp.float64),
        native_genotype_mean=jnp.asarray(np.mean(genotype_matrix_by_variant, axis=1), dtype=jnp.float64),
        genotype_imputed_dosage_square_sum=jnp.asarray(
            np.sum(genotype_matrix_by_variant**2, axis=1), dtype=jnp.float64
        ),
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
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


def test_linear_rejects_disabled_double_precision() -> None:
    """Never let the JAX runtime silently narrow the QT state to binary32."""
    fixture = build_linear_fixture()
    with jax.enable_x64(new_val=False), pytest.raises(RuntimeError, match="64-bit mode"):
        regenie2_linear_state.build_multi_linear_state(
            covariate_matrix=jnp.asarray(fixture.covariate_matrix),
            phenotype_matrix=jnp.asarray(fixture.phenotype_matrix),
        )


def test_linear_rounded_inputs_use_the_values_delivered_to_the_kernel() -> None:
    """Use a separate binary64 oracle for an already rounded binary32 source."""
    source = build_linear_fixture()
    delivered = LinearFixture(
        covariate_matrix=source.covariate_matrix.astype(np.float32).astype(np.float64),
        phenotype_matrix=source.phenotype_matrix.astype(np.float32).astype(np.float64),
        loco_prediction_matrix=source.loco_prediction_matrix.astype(np.float32).astype(np.float64),
        genotype_matrix_by_variant=source.genotype_matrix_by_variant.astype(np.float32).astype(np.float64),
    )
    shared = regenie2_linear_state.build_multi_linear_state(
        covariate_matrix=jnp.asarray(source.covariate_matrix, dtype=jnp.float32),
        phenotype_matrix=jnp.asarray(source.phenotype_matrix, dtype=jnp.float32),
    )
    chromosome = regenie2_linear_state.build_multi_linear_chromosome_state(
        state=shared,
        loco_prediction_matrix=jnp.asarray(source.loco_prediction_matrix, dtype=jnp.float32),
    )
    decoded = delivered.genotype_matrix_by_variant
    means = np.mean(decoded, axis=1).astype(np.float32)
    squares = np.sum(decoded**2, axis=1).astype(np.float32)
    observed = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome,
        genotype_matrix_by_variant=jnp.asarray(decoded, dtype=jnp.float32),
        native_genotype_mean=jnp.asarray(means),
        genotype_imputed_dosage_square_sum=jnp.asarray(squares),
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
    )
    expected = compute_linear_reference_with_genotype_statistics(
        fixture=delivered,
        genotype_means=means.astype(np.float64),
        imputed_dosage_square_sum=squares.astype(np.float64),
    )
    assert_linear_statistics_match_reference(observed, expected)
    for field in (observed.beta, observed.standard_error, observed.chi_squared, observed.log10_p_value):
        assert field.dtype == jnp.float64


def test_linear_row_norm_preserves_small_contributions_in_any_order() -> None:
    """Recover a sum of squares whose leading value dwarfs each small term."""
    values = np.ones(1025, dtype=np.float64)
    values[0] = 2.0**30
    rows = np.stack([values, values[::-1], np.roll(values, 500), np.zeros_like(values)])
    expected = np.asarray([math.fsum(entry * entry for entry in row) for row in rows])
    observed = jax.jit(regenie2_linear_state.stable_row_sum_squares)(jnp.asarray(rows))
    np.testing.assert_array_equal(np.asarray(observed), expected)


def test_packed8_decode_matches_probability_definition() -> None:
    """Decode probability bytes through the BGEN eight-bit dosage equation."""
    packed_probabilities = jnp.asarray(
        [[[255, 0], [0, 0], [0, 255], [64, 127]]],
        dtype=jnp.uint8,
    )

    observed = genotype.decode_packed8_linear_dosage(packed_probabilities)

    assert observed.dtype == jnp.float64
    tests.numerical.assert_absolute_difference_less_than(
        observed,
        np.asarray([[0.0, 2.0, 1.0, 1.0]], dtype=np.float64),
        2.0 * float(np.finfo(np.float64).eps),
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

    result = genotype.build_regenie_flipped_genotypes(
        genotype_matrix, native_genotype_mean=jnp.asarray([1.0, 1.0, 1.5], dtype=jnp.float32)
    )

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
    # These shifts and scales also survive the legacy binary32 boundary.
    np.testing.assert_array_equal(transformed_covariates.astype(np.float32).astype(np.float64), transformed_covariates)
    chromosome_state = build_linear_chromosome_state(transformed_fixture)
    observed = score_linear_dosages(chromosome_state, fixture.genotype_matrix_by_variant)

    assert_linear_statistics_match_reference(observed, compute_linear_reference(fixture))
    assert_linear_statistics_match_reference(observed, compute_linear_reference(transformed_fixture))
    assert float(np.asarray(chromosome_state.degrees_of_freedom)) == 6.0
    assert chromosome_state.score_left_hand_matrix.dtype == jnp.float64


@dataclass(frozen=True)
class NullVarianceReference:
    """Unrounded null norm and variant standard errors for one stress-test trait."""

    adjusted_sum_squares: decimal.Decimal
    standard_errors: tuple[decimal.Decimal, ...]


def compute_precise_null_variance(fixture: LinearFixture, trait: int) -> NullVarianceReference:
    """Project the two-column design exactly and evaluate remaining roots with 70 digits."""
    design = fixture.covariate_matrix
    assert design.shape[1] == 2 and np.all(design[:, 0] == 1.0)
    degrees_of_freedom = design.shape[0] - 2
    covariate = [fractions.Fraction(float(value)) for value in design[:, 1]]
    mean = sum(covariate, fractions.Fraction()) / len(covariate)
    centered = [value - mean for value in covariate]
    denominator = sum((value * value for value in centered), fractions.Fraction())

    def residuals(values: npt.NDArray[np.float64]) -> list[decimal.Decimal]:
        """Use the intercept and one centred covariate to avoid SVD roundoff."""
        exact = [fractions.Fraction(float(value)) for value in values]
        average = sum(exact, fractions.Fraction()) / len(exact)
        products = (value * coordinate for value, coordinate in zip(exact, centered, strict=True))
        slope = sum(products, fractions.Fraction()) / denominator
        residual = (value - average - slope * coordinate for value, coordinate in zip(exact, centered, strict=True))
        return [decimal.Decimal(value.numerator) / decimal.Decimal(value.denominator) for value in residual]

    def squared_norm(values: list[decimal.Decimal]) -> decimal.Decimal:
        """Retain precision even when the adjusted norm exceeds 10⁸."""
        return sum((value * value for value in values), decimal.Decimal(0))

    with decimal.localcontext() as context:
        context.prec = 70
        phenotype = residuals(fixture.phenotype_matrix[trait])
        scale = (squared_norm(phenotype) / degrees_of_freedom).sqrt()
        predictions = fixture.loco_prediction_matrix[trait]
        adjusted = [
            value - scale * decimal.Decimal.from_float(float(prediction))
            for value, prediction in zip(phenotype, predictions, strict=True)
        ]
        total = squared_norm(adjusted)
        null_variance = total / degrees_of_freedom
        errors = tuple(
            (null_variance / squared_norm(residuals(genotype))).sqrt()
            for genotype in fixture.genotype_matrix_by_variant
        )
        return NullVarianceReference(total, errors)


def test_precise_null_variance_matches_ordinary_reference() -> None:
    """Cross-check the independent references where the ordinary SVD is well resolved."""
    fixture = build_linear_fixture()
    reference = compute_linear_reference(fixture)
    for trait, errors in enumerate(reference.standard_error):
        precise = compute_precise_null_variance(fixture, trait)
        tests.numerical.assert_absolute_difference_less_than(
            errors, [float(error) for error in precise.standard_errors], 1.0e-12
        )
        assert abs(reference.adjusted_residual_sum_squares[trait] - float(precise.adjusted_sum_squares)) < 1.0e-12


def test_linear_loco_covariate_components_enter_null_variance() -> None:
    """Keep LOCO covariate components in the null variance and remove them from the score numerator."""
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
    observed = score_linear_dosages(chromosome_state, fixture.genotype_matrix_by_variant)
    baseline_state = build_linear_chromosome_state(baseline_fixture)

    baseline_reference = compute_linear_reference(baseline_fixture)
    transformed_reference = compute_linear_reference(transformed_fixture)
    baseline_observed = score_linear_dosages(baseline_state, fixture.genotype_matrix_by_variant)
    assert_linear_statistics_match_reference(baseline_observed, baseline_reference)
    tests.numerical.assert_absolute_difference_less_than(
        observed.beta, baseline_reference.beta, LINEAR_BETA_ABSOLUTE_TOLERANCE
    )
    assert np.all(np.asarray(observed.standard_error) > baseline_reference.standard_error)
    tests.numerical.assert_absolute_difference_less_than(
        observed.chi_squared, transformed_reference.chi_squared, LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.log10_p_value, transformed_reference.log10_p_value, LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.beta, transformed_reference.beta, LINEAR_BETA_ABSOLUTE_TOLERANCE
    )

    # For the second trait, adjacent binary64 norms are already more than 1e-7 apart.
    # Compare the delivered values directly with the unrounded reference.
    observed_norms = np.asarray(chromosome_state.adjusted_residual_sum_squares)
    observed_errors = np.asarray(observed.standard_error)
    assert observed_norms.shape == transformed_reference.adjusted_residual_sum_squares.shape
    assert observed_errors.shape == transformed_reference.standard_error.shape
    discrepancies: list[str] = []
    for trait, errors in enumerate(observed_errors):
        reference = compute_precise_null_variance(transformed_fixture, trait)
        norm_error = abs(decimal.Decimal.from_float(float(observed_norms[trait])) - reference.adjusted_sum_squares)
        if not norm_error < decimal.Decimal("1e-7"):
            discrepancies.append(f"trait {trait}: absolute residual sum of squares error {norm_error}")
        for variant, (actual, expected) in enumerate(zip(errors, reference.standard_errors, strict=True)):
            difference = abs(decimal.Decimal.from_float(float(actual)) - expected)
            if not difference < decimal.Decimal.from_float(LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE):
                discrepancies.append(
                    f"trait {trait}, variant {variant}: absolute standard error difference {difference}"
                )
    assert not discrepancies, "\n".join(discrepancies)


def test_linear_phenotype_covariate_components_preserve_statistics() -> None:
    """Remove large phenotype covariate components before score evaluation."""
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
    chromosome_state = build_linear_chromosome_state(transformed_fixture)
    observed = score_linear_dosages(chromosome_state, transformed_fixture.genotype_matrix_by_variant)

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
    observed = score_linear_dosages(chromosome_state, genotype_matrix_by_variant)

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


def test_linear_score_without_intercept_uses_unshifted_dosages() -> None:
    """Compare a high-frequency variant against an unshifted least-squares fit."""
    fixture = build_linear_fixture()
    covariates = fixture.covariate_matrix[:, 1:]
    genotypes = fixture.genotype_matrix_by_variant[1:2]
    assert np.all(np.mean(genotypes, axis=1) > 1.0)
    no_intercept = LinearFixture(
        covariate_matrix=covariates,
        phenotype_matrix=fixture.phenotype_matrix,
        loco_prediction_matrix=np.zeros_like(fixture.loco_prediction_matrix),
        genotype_matrix_by_variant=genotypes,
    )
    chromosome_state = build_linear_chromosome_state(no_intercept)
    observed = score_linear_dosages(chromosome_state, genotypes)
    reference = compute_linear_reference(no_intercept)
    direct_design = np.column_stack([covariates, genotypes.T])
    coefficients = np.linalg.lstsq(direct_design, fixture.phenotype_matrix.T, rcond=None)[0]
    tests.numerical.assert_absolute_difference_less_than(
        observed.beta, coefficients[-1:, :].T, LINEAR_BETA_ABSOLUTE_TOLERANCE
    )
    assert_linear_statistics_match_reference(observed, reference)


def test_linear_projection_without_intercept_preserves_column_span() -> None:
    """Leave means intact when there is no leading intercept to absorb them."""
    fixture = build_linear_fixture()
    covariate_matrix = fixture.covariate_matrix[:, 1:]
    shared_state = regenie2_linear_state.build_multi_linear_state(
        covariate_matrix=jnp.asarray(covariate_matrix, dtype=jnp.float64),
        phenotype_matrix=jnp.asarray(fixture.phenotype_matrix, dtype=jnp.float64),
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
    observed = score_linear_dosages(chromosome_state, fixture.genotype_matrix_by_variant)

    np.testing.assert_array_equal(np.asarray(chromosome_state.adjusted_residual_sum_squares), np.zeros(1))
    np.testing.assert_array_equal(np.asarray(observed.beta), np.zeros((1, fixture.genotype_matrix_by_variant.shape[0])))
    for values in (observed.standard_error, observed.chi_squared, observed.log10_p_value):
        assert bool(np.all(np.isnan(np.asarray(values))))


def test_linear_covariate_only_adjustment_keeps_positive_null_variance() -> None:
    """A covariate-only remainder contributes variance but no association signal."""
    covariates = np.asarray([[1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [1.0, -1.0]])
    standardized = np.asarray([[1.0, -1.0, 0.0, 0.0]])
    fixture = LinearFixture(
        covariate_matrix=covariates,
        phenotype_matrix=4.0 * standardized,
        loco_prediction_matrix=standardized + 0.125 * covariates[:, 1],
        genotype_matrix_by_variant=np.asarray([[0.0, 2.0, 0.0, 2.0]]),
    )
    chromosome_state = build_linear_chromosome_state(fixture)
    observed = score_linear_dosages(chromosome_state, fixture.genotype_matrix_by_variant)
    tests.numerical.assert_absolute_difference_less_than(chromosome_state.adjusted_residual_sum_squares, [1.0], 1.0e-7)
    tests.numerical.assert_absolute_difference_less_than(
        observed.standard_error, [[math.sqrt(1.0 / 8.0)]], LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(observed.beta, [[0.0]], LINEAR_BETA_ABSOLUTE_TOLERANCE)
    tests.numerical.assert_absolute_difference_less_than(
        observed.chi_squared, [[0.0]], LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.log10_p_value, [[0.0]], LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE
    )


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
    observed = score_linear_dosages(chromosome_state, zero_variance_fixture.genotype_matrix_by_variant)

    np.testing.assert_array_equal(np.asarray(chromosome_state.adjusted_residual_sum_squares), np.zeros(1))
    assert bool(np.all(np.isnan(np.asarray(observed.chi_squared))))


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
    observed = score_linear_dosages(chromosome_state, fixture.genotype_matrix_by_variant)

    assert bool(np.all(np.asarray(chromosome_state.adjusted_residual_sum_squares) > 0.0))
    assert_linear_statistics_match_reference(observed, compute_linear_reference(small_variance_fixture))


def test_linear_chunk_matches_independent_numpy_reference() -> None:
    """Validate beta, uncertainty, chi-square, and tail probability together."""
    fixture = build_linear_fixture()
    chromosome_state = build_linear_chromosome_state(fixture)
    reference = compute_linear_reference(fixture)

    observed = score_linear_dosages(chromosome_state, fixture.genotype_matrix_by_variant)

    assert_linear_statistics_match_reference(observed, reference)
    assert observed.correction_code is None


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
    observed = score_linear_dosages(build_linear_chromosome_state(converted), fixture.genotype_matrix_by_variant)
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
    # The first supplied mean crosses one, so recomputing the mean would select
    # the wrong square sum. The final row still uses its supplied square sum.
    native_genotype_means = direct_genotype_means + np.asarray([0.25, -0.02, 0.04], dtype=np.float64)
    native_genotype_square_sums = direct_genotype_square_sums + np.asarray(
        [0.75, 1.25, 0.50],
        dtype=np.float64,
    )
    reference = compute_linear_reference_with_genotype_statistics(
        fixture=fixture,
        genotype_means=native_genotype_means,
        imputed_dosage_square_sum=native_genotype_square_sums,
    )

    direct = score_linear_dosages(chromosome_state, fixture.genotype_matrix_by_variant)
    summarized = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(fixture.genotype_matrix_by_variant),
        native_genotype_mean=jnp.asarray(native_genotype_means),
        genotype_imputed_dosage_square_sum=jnp.asarray(native_genotype_square_sums),
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
    )

    assert float(np.max(np.abs(np.asarray(summarized.beta) - np.asarray(direct.beta)))) > 1.0e-3
    assert_linear_statistics_match_reference(summarized, reference)


def test_linear_large_cohort_rare_alleles_match_float64_reference() -> None:
    """Preserve rare-allele variance through dense and packed8 paths with rounded native moments."""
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
    # Deliberately round the exact integer summaries the way the old
    # packed8 path did. Reconstructing shifted squares would give 4.75
    # for these delivered values even though the true sum is 5.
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

    decoded_result = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=jnp.asarray(genotype_matrix_by_variant, dtype=jnp.float32),
        native_genotype_mean=jnp.asarray(native_genotype_means),
        genotype_imputed_dosage_square_sum=jnp.asarray(native_genotype_square_sums),
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
    )
    packed_result = regenie2_linear_score.compute_multi_linear_chunk_packed8_donating_inputs(
        chromosome_state=chromosome_state,
        packed_probability_pairs_by_variant=jnp.asarray(packed_probabilities),
        native_genotype_mean=jnp.asarray(native_genotype_means),
        genotype_imputed_dosage_square_sum=jnp.asarray(native_genotype_square_sums),
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-7,
    )
    for observed in (decoded_result, packed_result):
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


def test_linear_monomorphic_variant_produces_invalid_statistics() -> None:
    """Reject a variant with no residual variance after covariate projection."""
    fixture = build_linear_fixture()
    chromosome_state = build_linear_chromosome_state(fixture)
    observed = score_linear_dosages(chromosome_state, np.ones((1, fixture.covariate_matrix.shape[0]), dtype=np.float64))

    assert bool(np.all(np.isnan(np.asarray(observed.beta))))
    assert bool(np.all(np.isnan(np.asarray(observed.standard_error))))
    assert bool(np.all(np.isnan(np.asarray(observed.chi_squared))))
    assert bool(np.all(np.isnan(np.asarray(observed.log10_p_value))))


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
    decoded_genotypes = genotype.decode_packed8_linear_dosage(packed_probabilities)
    decoded_fixture = LinearFixture(
        covariate_matrix=fixture.covariate_matrix,
        phenotype_matrix=fixture.phenotype_matrix,
        loco_prediction_matrix=fixture.loco_prediction_matrix,
        genotype_matrix_by_variant=np.asarray(
            [[0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0], [0.0, 1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 2.0]],
            dtype=np.float64,
        ),
    )
    reference = compute_linear_reference(decoded_fixture)
    genotype_means = np.mean(decoded_fixture.genotype_matrix_by_variant, axis=1)
    square_sums = np.sum(decoded_fixture.genotype_matrix_by_variant**2, axis=1)

    packed_result = regenie2_linear_score.compute_multi_linear_chunk_packed8_donating_inputs(
        chromosome_state=chromosome_state,
        packed_probability_pairs_by_variant=packed_probabilities,
        native_genotype_mean=jnp.asarray(genotype_means, dtype=jnp.float64),
        genotype_imputed_dosage_square_sum=jnp.asarray(square_sums, dtype=jnp.float64),
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-6,
    )
    decoded_result = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome_state,
        genotype_matrix_by_variant=decoded_genotypes,
        native_genotype_mean=jnp.asarray(genotype_means, dtype=jnp.float64),
        genotype_imputed_dosage_square_sum=jnp.asarray(square_sums, dtype=jnp.float64),
        linear_minimum_variance=1.0e-8,
        linear_relative_variance_tolerance=1.0e-6,
    )

    assert_linear_statistics_match_reference(packed_result, reference)
    assert_linear_statistics_match_reference(decoded_result, reference)


def test_linear_panel_width_preserves_single_trait_bits() -> None:
    """Hold a trait and its 3,840 participants fixed while varying panel width and order."""
    sample_count = 3840
    random = np.random.default_rng(4502202601)
    covariates = np.column_stack([np.ones(sample_count), random.normal(size=(sample_count, 3))])
    phenotypes = random.normal(size=(8, sample_count))
    predictions = random.normal(size=(8, sample_count))
    genotypes = random.integers(0, 3, size=(400, sample_count)).astype(np.float64)
    # Extend the panel after drawing the original eight traits and genotypes.
    phenotypes = np.vstack((phenotypes, random.normal(size=sample_count)))
    predictions = np.vstack((predictions, random.normal(size=sample_count)))

    def evaluate(order: list[int]) -> list[npt.NDArray[np.uint64]]:
        target = order.index(0)
        group = regenie2_linear_state.build_multi_linear_state(jnp.asarray(covariates), jnp.asarray(phenotypes[order]))
        chromosome = regenie2_linear_state.build_multi_linear_chromosome_state(group, jnp.asarray(predictions[order]))
        assert chromosome.centered_covariate_matrix is group.centered_covariate_matrix
        assert chromosome.covariate_column_norms is group.covariate_column_norms
        assert chromosome.triangular_factor is group.triangular_factor
        assert chromosome.score_left_hand_matrix.shape == (covariates.shape[1] + len(order), sample_count)
        statistics = regenie2_linear_score.compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs(
            chromosome_state=chromosome,
            genotype_matrix_by_variant=jnp.asarray(genotypes),
            native_genotype_mean=jnp.asarray(genotypes.mean(axis=1)),
            genotype_imputed_dosage_square_sum=jnp.asarray(np.sum(genotypes**2, axis=1)),
            linear_minimum_variance=1.0e-8,
            linear_relative_variance_tolerance=1.0e-7,
        )
        target_arrays = [
            group.phenotype_residual_matrix[target],
            group.phenotype_residual_scales[target],
            chromosome.adjusted_residual_sum_squares[target],
            chromosome.adjusted_residual_projection_coordinate_matrix[target],
            chromosome.score_left_hand_matrix[covariates.shape[1] + target],
            statistics.beta[target],
            statistics.standard_error[target],
            statistics.chi_squared[target],
            statistics.log10_p_value[target],
        ]
        assert all(array.dtype == jnp.float64 for array in target_arrays)
        return [np.asarray(array).view(np.uint64) for array in target_arrays]

    single = evaluate([0])
    for order in (
        [0, 1],
        [1, 0],
        [1, 0, 2],
        [3, 2, 1, 0],
        [1, 2, 3, 4, 0],
        [7, 6, 5, 4, 0, 3, 2, 1],
        [1, 2, 3, 4, 5, 6, 7, 8, 0],
    ):
        for observed, expected in zip(evaluate(order), single, strict=True):
            np.testing.assert_array_equal(observed, expected, strict=True, err_msg=str(order))
