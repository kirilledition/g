"""Protect candidate membership at both sides of binary score cutoffs."""

from __future__ import annotations

import dataclasses
import math

import jax.numpy as jnp
import numpy as np
import pytest

import tests.numerical
import tests.test_regenie2_binary as binary_reference
from g import types
from g.compute.regenie2_binary import correction, score, state
from g.compute.regenie2_binary import result as score_result


@pytest.mark.parametrize(
    ("threshold", "repetitions", "amplitudes", "remainders"),
    [
        (0.05, 1, [2146348032, 2147151872, 2146379776], [1421524480, 1422056960, 1421545984]),
        (5.0e-8, 14, [2147144192, 2146964992, 2145706496], [1328190464, 1328079872, 1327302656]),
    ],
)
def test_score_and_firth_selection_agree_across_rounded_ties(
    threshold: float,
    repetitions: int,
    amplitudes: list[int],
    remainders: list[int],
) -> None:
    """Distinguish neighboring BGEN scores that collapse to one float32 value."""
    # Cases and controls have opposite deviations from dosage one. Each
    # mirrored pair shares its covariate, so the deviations are orthogonal
    # to both design columns and the fitted probability is exactly one half.
    sample_count = 64
    covariate = np.tile([-1.0, 1.0], sample_count // 2)
    labels = np.repeat([1.0, 0.0], sample_count // 2)
    shared = state.build_multi_binary_state(
        jnp.asarray(np.column_stack((np.ones(sample_count), covariate))),
        jnp.asarray(labels[None, :]),
    )
    configuration = binary_reference.build_binary_score_config()
    chromosome = state.build_multi_binary_score_chromosome_state(
        shared, jnp.zeros_like(shared.phenotype_matrix), configuration
    )
    deviations = np.zeros((len(amplitudes), sample_count // 2))
    deviations[:, :repetitions] = np.asarray(amplitudes)[:, None]
    deviations[:, repetitions] = remainders
    deviations /= 2**32 - 1
    centered = np.column_stack((deviations, -deviations))
    dosages = np.vstack((1.0 + centered, 1.0 - centered))

    # The numerator and denominator use integer masses until the final division.
    expected_statistics = np.tile(
        [
            2 * (repetitions * amplitude + remainder) ** 2 / (repetitions * amplitude**2 + remainder**2)
            for amplitude, remainder in zip(amplitudes, remainders, strict=True)
        ],
        2,
    )
    expected_logs = binary_reference.compute_negative_log10_chi_square_probability(expected_statistics)
    expected_candidates = expected_logs > -math.log10(threshold)
    np.testing.assert_array_equal(expected_candidates, [False, True, True] * 2)
    assert len(np.unique(expected_logs.astype(np.float32))) == 1

    def evaluate(candidate_threshold: float | None) -> score_result.Regenie2MultiBinaryScoreChunkResult:
        return score.compute_multi_binary_score_test_oriented_variant_major(
            chromosome_state=chromosome,
            genotype_matrix_by_variant=jnp.asarray(dosages),
            firth_candidate_p_threshold=candidate_threshold,
            minimum_variance=configuration.numerical.minimum_variance,
            relative_variance_tolerance=configuration.numerical.relative_variance_tolerance,
            native_genotype_mean=jnp.ones(dosages.shape[0], dtype=jnp.float32),
        )

    paired = evaluate(None)
    selected = evaluate(threshold)
    observed_candidates = np.asarray(selected.correction_code[0]) == types.BinaryCorrectionCode.FIRTH_SUCCESS.value
    np.testing.assert_array_equal(observed_candidates, expected_candidates)
    np.testing.assert_array_equal(observed_candidates, np.asarray(paired.log10_p_value[0]) > -math.log10(threshold))
    for observed in (paired, selected):
        assert observed.chi_squared.dtype == jnp.float64
        assert observed.log10_p_value.dtype == jnp.float64
        tests.numerical.assert_absolute_difference_less_than(observed.chi_squared[0], expected_statistics, 1.0e-11)
        tests.numerical.assert_absolute_difference_less_than(observed.log10_p_value[0], expected_logs, 1.0e-11)


@pytest.mark.parametrize("threshold", [0.05, 5.0e-8])
def test_adjacent_log_probabilities_use_strict_float64_cutoff(threshold: float) -> None:
    """Select only a valid row strictly above the log-scale threshold."""
    cutoff = -math.log10(threshold)
    result = correction.build_correction_code(
        jnp.asarray(
            [math.nextafter(cutoff, -math.inf), cutoff, math.nextafter(cutoff, math.inf), cutoff + 1.0],
            dtype=jnp.float64,
        ),
        jnp.asarray([True, True, True, False]),
        threshold,
    )
    np.testing.assert_array_equal(
        result,
        [
            types.BinaryCorrectionCode.SCORE_SUCCESS.value,
            types.BinaryCorrectionCode.SCORE_SUCCESS.value,
            types.BinaryCorrectionCode.FIRTH_SUCCESS.value,
            types.BinaryCorrectionCode.SCORE_FAILED.value,
        ],
    )


def test_weight_floor_does_not_add_information_to_covariate_span() -> None:
    """Reject a collinear genotype even when one stratum has tiny weights."""
    covariate = np.repeat([1.0, -1.0], 4)
    shared = state.build_multi_binary_state(
        jnp.asarray(np.column_stack((np.ones(8), covariate))),
        jnp.asarray([[1.0, 0.0] * 4]),
    )
    configuration = binary_reference.build_binary_score_config()
    configuration = dataclasses.replace(
        configuration,
        numerical=dataclasses.replace(
            configuration.numerical, minimum_probability=1.0e-6, relative_variance_tolerance=1.0e-6
        ),
    )
    chromosome = state.build_multi_binary_score_chromosome_state(
        shared, jnp.asarray([[16.0, -16.0, 16.0, -16.0, 0.0, 0.0, 0.0, 0.0]]), configuration
    )
    assert bool(chromosome.null_logistic_converged[0])
    observed = score.compute_multi_binary_score_test_variant_major(
        chromosome_state=chromosome,
        genotype_matrix_by_variant=jnp.asarray([1.0 + covariate, 1.0 - covariate, np.tile([1.0, 0.0], 4)]),
        firth_candidate_p_threshold=None,
        minimum_variance=configuration.numerical.minimum_variance,
        relative_variance_tolerance=configuration.numerical.relative_variance_tolerance,
        native_genotype_mean=None,
    )
    np.testing.assert_array_equal(
        observed.correction_code[0],
        [
            types.BinaryCorrectionCode.SCORE_FAILED.value,
            types.BinaryCorrectionCode.SCORE_FAILED.value,
            types.BinaryCorrectionCode.SCORE_SUCCESS.value,
        ],
    )
    np.testing.assert_array_equal(np.isfinite(observed.log10_p_value[0]), [False, False, True])


@pytest.mark.parametrize("repetitions", [1, 5])
def test_packed_score_selects_both_alleles_from_integer_probabilities(repetitions: int) -> None:
    """Exercise strict selection before and across the 256-sample tile boundary."""
    # The first contrast is just outside p < 0.05, the second just inside
    # p < 5e-8. Dividing in float32 can reverse both decisions. Each code
    # occurs with both covariate signs. The first half are cases.
    numerators = np.repeat(
        [
            [
                129,
                109,
                130,
                108,
                130,
                108,
                130,
                108,
                130,
                108,
                130,
                108,
                121,
                117,
                119,
                119,
                124,
                104,
                125,
                103,
                125,
                103,
                125,
                103,
                114,
                126,
                104,
                118,
                112,
                115,
                115,
                115,
            ],
            [
                79,
                61,
                79,
                61,
                80,
                60,
                70,
                81,
                61,
                81,
                61,
                71,
                71,
                71,
                71,
                71,
                64,
                46,
                65,
                45,
                65,
                45,
                65,
                45,
                66,
                46,
                66,
                46,
                56,
                56,
                56,
                56,
            ],
        ],
        2,
        axis=1,
    )
    sample_count = numerators.shape[1]
    case_count = sample_count // 2
    difference = numerators[:, :case_count].sum(axis=1) - numerators[:, case_count:].sum(axis=1)
    denominator = sample_count * (numerators**2).sum(axis=1) - numerators.sum(axis=1) ** 2
    expected = repetitions * sample_count * difference**2 / denominator
    # The repeated design multiplies chi-square and the reference cutoff
    # by the same factor. Its final 64 samples occupy a separate tile.
    covariate = np.tile([-1.0, 1.0], repetitions * case_count)
    labels = np.tile(np.repeat([1.0, 0.0], case_count), repetitions)
    configuration = binary_reference.build_binary_score_config()
    shared = state.build_multi_binary_state(
        jnp.asarray(np.column_stack((np.ones_like(labels), covariate))),
        jnp.asarray(labels[None, :]),
    )
    chromosome = state.build_multi_binary_score_chromosome_state(
        shared, jnp.zeros_like(shared.phenotype_matrix), configuration
    )
    codes = np.tile(numerators, repetitions)
    pairs = np.concatenate([np.stack([255 - codes, codes], axis=-1), np.stack([np.zeros_like(codes), codes], axis=-1)])
    means = numerators.mean(axis=1) / 255
    for index, threshold in enumerate([0.05, 5.0e-8]):
        scaled_threshold = threshold
        if repetitions > 1:
            boundary = [3.8414588206941254, 29.716785489763062][index]
            scaled_threshold = math.erfc(math.sqrt(repetitions * boundary / 2))
        observed = score.compute_multi_binary_score_test_packed8_core(
            chromosome_state=chromosome,
            packed_probability_pairs_by_variant=jnp.asarray(pairs, dtype=jnp.uint8),
            firth_candidate_p_threshold=scaled_threshold,
            minimum_variance=configuration.numerical.minimum_variance,
            relative_variance_tolerance=configuration.numerical.relative_variance_tolerance,
            native_genotype_mean=jnp.asarray(np.concatenate([means, 2 - means]), dtype=jnp.float32),
        )
        tests.numerical.assert_absolute_difference_less_than(observed.chi_squared[0], np.tile(expected, 2), 1.0e-10)
        np.testing.assert_array_equal(
            observed.correction_code[0],
            [types.BinaryCorrectionCode.SCORE_SUCCESS.value, types.BinaryCorrectionCode.FIRTH_SUCCESS.value] * 2,
        )
