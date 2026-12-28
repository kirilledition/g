"""Test quantitative identifiability and per-trait failures before host classification."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

import tests.test_regenie2_linear
from g.compute.regenie2_linear import score, state


@pytest.mark.parametrize(("minimum", "relative"), [(1.0e-8, 1.0e-6), (2.0**-126, 2.0**-126)])
def test_intercept_absorbs_fractional_dosages_with_distinct_encodings(minimum: float, relative: float) -> None:
    """Keep both singletons while rejecting three constant dosages in either delivery path."""
    # A constant column of three absorbs ones exactly even though the fitted
    # coefficient 1/3 cannot be represented in binary64. Both floors are positive.
    group = state.build_multi_linear_state(jnp.full((8, 1), 3.0), jnp.asarray([[-1.0, 1.0] * 4]))
    chromosome = state.build_multi_linear_chromosome_state(group, jnp.zeros((1, 8)))
    pairs = np.asarray(
        [
            [[192, 0], [176, 32]] * 4,
            [[63, 0], [47, 32]] * 4,
            [[127, 1], [126, 3]] * 4,
            [[255, 0]] * 7 + [[0, 255]],
            [[0, 0]] * 7 + [[0, 255]],
        ],
        dtype=np.uint8,
    )
    numerators = 510 - 2 * pairs[:, :, 0].astype(np.int64) - pairs[:, :, 1]
    means = jnp.asarray(numerators.sum(axis=1) / 255.0 / 8)
    squares = jnp.asarray((numerators**2).sum(axis=1) / 255.0**2)
    packed = score.compute_multi_linear_chunk_packed8(
        chromosome_state=chromosome,
        packed_probability_pairs_by_variant=jnp.asarray(pairs),
        native_genotype_mean=means,
        genotype_imputed_dosage_square_sum=squares,
        linear_minimum_variance=minimum,
        linear_relative_variance_tolerance=relative,
    )
    dense = score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome,
        genotype_matrix_by_variant=jnp.asarray(numerators / 255.0),
        native_genotype_mean=means,
        genotype_imputed_dosage_square_sum=squares,
        linear_minimum_variance=minimum,
        linear_relative_variance_tolerance=relative,
    )
    for observed in (packed, dense):
        for field in (observed.beta, observed.standard_error, observed.chi_squared, observed.log10_p_value):
            assert np.isnan(np.asarray(field)[:, :3]).all()
            assert np.isfinite(np.asarray(field)[:, 3:]).all()
        np.testing.assert_allclose(np.asarray(observed.beta)[0, 3:], [8.0 / 7.0, -8.0 / 7.0], atol=1.0e-12, rtol=0)


def test_constant_dosages_without_intercept_obey_strict_absolute_floor() -> None:
    """A centered design leaves the squared norm of each constant dosage equal to four times its square."""
    group = state.build_multi_linear_state(jnp.asarray([[-1.0], [1.0]] * 2), jnp.asarray([[1.0, 1.0, 3.0, 3.0]]))
    chromosome = state.build_multi_linear_chromosome_state(group, jnp.zeros((1, 4)))
    # All four entries of the third variant have exactly the cutoff dosage.
    dosages = np.asarray([0.0, 2.0**-17, 2.0**-16, 2.0**-15, 0.5, 1.5, 2.0])
    observed = score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
        chromosome_state=chromosome,
        genotype_matrix_by_variant=jnp.asarray(np.repeat(dosages[:, None], 4, axis=1)),
        native_genotype_mean=jnp.asarray(dosages),
        genotype_imputed_dosage_square_sum=jnp.asarray(4 * dosages**2),
        linear_minimum_variance=2.0**-30,
        linear_relative_variance_tolerance=1.0e-6,
    )
    for field in (observed.beta, observed.standard_error, observed.chi_squared, observed.log10_p_value):
        assert np.isnan(np.asarray(field)[:, :3]).all()
        assert np.isfinite(np.asarray(field)[:, 3:]).all()
    np.testing.assert_allclose(np.asarray(observed.beta)[0, 3:], 2.0 / dosages[3:], atol=1.0e-10, rtol=0)
    np.testing.assert_allclose(np.asarray(observed.chi_squared)[0, 3:], 2.4, atol=1.0e-12, rtol=0)


def test_covariate_span_and_zero_null_variance_are_local_to_each_pair() -> None:
    """Distinguish exact fits, a valid zero score and a covariance square beyond binary32 range."""
    first = np.tile([-1.0, 1.0], 8)
    second = np.tile([-1.0, -1.0, 1.0, 1.0], 4)
    response = first * second
    independent = np.repeat([-1.0, 1.0], 8)
    traits = np.stack([response, np.zeros_like(response), 3.0e18 * response])
    variants = np.stack([1.0 + first, 1.0 + 0.5 * (first + second), 1.0 + independent, 1.0 + response])
    design = np.column_stack([np.ones(16), first, second])
    group = state.build_multi_linear_state(jnp.asarray(design), jnp.asarray(traits))
    chromosome = state.build_multi_linear_chromosome_state(group, jnp.zeros_like(group.phenotype_residual_matrix))
    observed = tests.test_regenie2_linear.score_linear_dosages(chromosome, variants)
    expected_failure = np.asarray([[True, True, False, False], [True] * 4, [True, True, False, False]])
    for field in (observed.standard_error, observed.chi_squared, observed.log10_p_value):
        np.testing.assert_array_equal(np.isnan(np.asarray(field)), expected_failure)
    np.testing.assert_array_equal(np.asarray(observed.beta)[1, 2:], [0.0, 0.0])
    # All contrasts are orthogonal. The null variance is 16/13 on the unit scale.
    np.testing.assert_allclose(np.asarray(observed.chi_squared)[[0, 2], 2:], [[0.0, 13.0]] * 2, atol=1.0e-10, rtol=0)
    np.testing.assert_allclose(np.asarray(observed.standard_error)[0, 2:], 1 / math.sqrt(13), atol=1.0e-12, rtol=0)
