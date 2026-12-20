"""Preserve weak signed binary scores beside exact nulls in a full-rank design."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import tests.numerical
import tests.test_regenie2_binary as binary_reference
from g import types
from g.compute.regenie2_binary import config, score, state


# A 132-digit logistic fit on four equally sized cells gives the weak marker's
# statistics below. Centering the predictor makes the null intercept zero by
# symmetry. The interaction alone has zero score in either allele orientation.
@pytest.mark.parametrize(
    ("increment", "power", "beta", "standard_error", "chi_squared", "log10_p_value"),
    [
        (0, 24, -0.007812499997726263, 31.999999991618154, 5.9604644771920966e-8, 8.460708323689945e-5),
        (0, 26, -0.0019531249995381472, 31.999999992491215, 3.7252902984483607e-9, 2.1150225801070135e-5),
        (48, 24, -0.0019531249995381472, 31.99999999249127, 3.7252902984483483e-9, 2.1150225801070135e-5),
        (48, 26, 0.003906249999033662, 31.999999992316592, 1.4901161193630813e-8, 4.2301481593384014e-5),
    ],
    ids=["add0-24", "add0-26", "add48-24", "add48-26"],
)
@pytest.mark.parametrize("permuted", [False, True], ids=["original", "permuted"])
def test_binary_score_preserves_single_predictor_contrast(
    increment: int,
    power: int,
    beta: float,
    standard_error: float,
    chi_squared: float,
    log10_p_value: float,
    *,
    permuted: bool,
) -> None:
    """Keep both the predictor and 32-bit dosage contrasts in either sample order."""
    samples = np.arange(1024)
    if permuted:
        samples = np.random.default_rng(270430).permutation(samples)
    first = 2 * ((samples // 4) % 2) - 1
    second = 2 * ((samples // 8) % 2) - 1
    interaction = first * second
    predictor = first + 2.0**-power * second
    intercept = np.ones(samples.size)
    design = np.column_stack([intercept, 50.0 + predictor])

    # Form each mirrored dosage directly from integer BGEN counts. Every row
    # has mean one. Adding 48 counts reverses the effect only at power 26.
    denominator = 2**32 - 1
    weak = 2**30 * first + 2**23 * interaction + increment * second
    control = denominator * interaction
    dosages = (denominator + np.stack([control, weak, -control, -weak])) / denominator
    fixture = binary_reference.BinaryFixture(
        covariate_matrix=np.column_stack([intercept, predictor]),
        phenotype_matrix=(1.0 + second[None, :]) / 2.0,
        loco_offset_matrix=np.zeros((1, samples.size)),
        genotype_matrix_by_variant=dosages,
    )
    numerical = config.BinaryNumericalConfig(
        minimum_probability=float(np.float32(1.0e-6)),
        minimum_variance=float(np.float32(1.0e-8)),
        relative_variance_tolerance=float(np.float32(1.0e-6)),
    )
    settings = config.BinaryScoreConfig(
        numerical=numerical,
        null_logistic=config.BinaryNullLogisticConfig(maximum_iterations=50, coefficient_tolerance=1.0e-6),
    )
    reference = binary_reference.compute_binary_score_reference(fixture, settings)
    prepared = state.prepare_multi_binary_state(jnp.asarray(design), jnp.asarray(fixture.phenotype_matrix))
    assert bool(prepared.has_full_column_rank)
    chromosome = state.build_multi_binary_score_chromosome_state(
        prepared.state, jnp.asarray(fixture.loco_offset_matrix), settings
    )
    assert bool(chromosome.null_logistic_converged[0])
    observed = score.compute_multi_binary_score_test_oriented_variant_major(
        chromosome_state=chromosome,
        genotype_matrix_by_variant=jnp.asarray(dosages),
        firth_candidate_p_threshold=None,
        minimum_variance=numerical.minimum_variance,
        relative_variance_tolerance=numerical.relative_variance_tolerance,
        native_genotype_mean=jnp.ones(4, dtype=jnp.float32),
    )
    np.testing.assert_array_equal(
        observed.correction_code, np.full((1, 4), types.BinaryCorrectionCode.SCORE_SUCCESS.value, dtype=np.uint8)
    )
    expected_beta = [[0.0, beta, 0.0, -beta]]
    control_error = 0.06250000000000011 if power == 24 else 0.0625
    expected_error = [[control_error, standard_error] * 2]
    np.testing.assert_array_equal(np.sign(reference.beta[:, 1::2]), np.sign([[beta, -beta]]))
    np.testing.assert_array_equal(np.sign(observed.beta), np.sign(expected_beta))
    for statistic in (observed.chi_squared, observed.log10_p_value):
        np.testing.assert_array_equal(np.asarray(statistic)[:, ::2], [[0.0, 0.0]])
        assert np.all(np.asarray(statistic)[:, 1::2] > 0.0)
    for actual, expected, target, limit in (
        (observed.beta, reference.beta, expected_beta, binary_reference.BINARY_BETA_ABSOLUTE_TOLERANCE),
        (
            observed.standard_error,
            reference.standard_error,
            expected_error,
            binary_reference.BINARY_STANDARD_ERROR_ABSOLUTE_TOLERANCE,
        ),
        (
            observed.chi_squared,
            reference.chi_squared,
            [[0.0, chi_squared] * 2],
            binary_reference.BINARY_CHI_SQUARED_ABSOLUTE_TOLERANCE,
        ),
        (
            observed.log10_p_value,
            reference.log10_p_value,
            [[0.0, log10_p_value] * 2],
            binary_reference.BINARY_LOG10_P_VALUE_ABSOLUTE_TOLERANCE,
        ),
    ):
        tests.numerical.assert_absolute_difference_less_than(expected, target, limit)
        tests.numerical.assert_absolute_difference_less_than(actual, expected, limit)
        tests.numerical.assert_absolute_difference_less_than(actual, target, limit)
