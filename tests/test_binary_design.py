"""Analytical binary scores for a full-rank design with nearly equal covariates."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

import tests.numerical
import tests.test_regenie2_binary as binary_reference
from g.compute.regenie2_binary import config, score, state


@pytest.mark.parametrize("swap_first_pair", [False, True])
def test_binary_score_preserves_identical_covariate_pairs(*, swap_first_pair: bool) -> None:
    """Swapping matched samples must preserve both allele orders and the analytical null."""
    samples_per_stratum = 130
    age_coordinate = np.repeat([-1.0, 1.0, -1.0, 1.0], samples_per_stratum)
    second_coordinate = np.repeat([-1.0, -1.0, 1.0, 1.0], samples_per_stratum)
    age = 50.0 + 10.0 * age_coordinate
    design = np.column_stack([np.ones(age.size), age, age + 2.0**-26 * second_coordinate])

    # Opposite outcomes and offsets give opposite residuals at zero null coefficients.
    direction = np.tile(np.resize([-1.0, 1.0, 1.0, -1.0], samples_per_stratum), 4)
    amplitudes = np.asarray([0.0, 2.0, 10.0, 16.0])
    offsets = direction * np.repeat(amplitudes, samples_per_stratum)
    interaction = age_coordinate * second_coordinate
    # Leave the first pair identical at both markers. In the zero-offset stratum,
    # eleven pairs align with the outcome and two pairs have the opposite sign.
    signal = np.zeros(age.size)
    signal[2:24] = direction[2:24]
    signal[24:28] = -direction[24:28]
    dosages = 1.0 + np.stack([interaction, -interaction, signal, -signal])
    order = np.arange(age.size)
    if swap_first_pair:
        order[:2] = [1, 0]

    numerical = config.BinaryNumericalConfig(
        minimum_probability=float(np.float32(1.0e-6)),
        minimum_variance=float(np.float32(1.0e-8)),
        relative_variance_tolerance=float(np.float32(1.0e-6)),
    )
    settings = config.BinaryScoreConfig(
        numerical=numerical,
        null_logistic=config.BinaryNullLogisticConfig(maximum_iterations=50, coefficient_tolerance=1.0e-6),
    )
    shared = state.build_multi_binary_state(jnp.asarray(design[order]), jnp.asarray((1.0 + direction[None, order]) / 2))
    chromosome = state.build_multi_binary_score_chromosome_state(shared, jnp.asarray(offsets[None, order]), settings)
    assert bool(chromosome.null_logistic_converged[0])
    observed = score.compute_multi_binary_score_test_oriented_variant_major(
        chromosome_state=chromosome,
        genotype_matrix_by_variant=jnp.asarray(dosages[:, order]),
        firth_candidate_p_threshold=None,
        minimum_variance=numerical.minimum_variance,
        relative_variance_tolerance=numerical.relative_variance_tolerance,
        native_genotype_mean=jnp.ones(4, dtype=jnp.float32),
    )

    # On the four strata the interaction is orthogonal to the intercept and both
    # coordinates. Its weighted residual is proportional to interaction / weight.
    tails = np.maximum(1.0 / (1.0 + np.exp(amplitudes)), numerical.minimum_probability)
    weights = tails * (1.0 - tails)
    interaction_information = 16.0 * samples_per_stratum / np.sum(1.0 / weights)
    # The within-pair signal is already orthogonal. Its 26 nonzero entries have weight 1/4.
    information = np.asarray([[interaction_information, interaction_information, 6.5, 6.5]])
    expected_score = np.asarray([[0.0, 0.0, 9.0, -9.0]])
    chi_squared = expected_score**2 / information
    log10_p_value = np.asarray([[-math.log10(math.erfc(math.sqrt(value / 2))) for value in chi_squared[0]]])
    tests.numerical.assert_absolute_difference_less_than(
        observed.beta, expected_score / information, binary_reference.BINARY_BETA_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.standard_error, 1.0 / np.sqrt(information), binary_reference.BINARY_STANDARD_ERROR_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.chi_squared, chi_squared, binary_reference.BINARY_CHI_SQUARED_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.log10_p_value, log10_p_value, binary_reference.BINARY_LOG10_P_VALUE_ABSOLUTE_TOLERANCE
    )
