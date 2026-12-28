"""Check the QT variance decision against analytic projections at the threshold."""

from __future__ import annotations

import fractions
import math
import unittest.mock

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

import tests.numerical
import tests.test_regenie2_linear
from g.compute.regenie2_linear import score, state

SAMPLE_COUNT = 1024
NATIVE_MINIMUM = float(np.float32(1.0e-8))
NATIVE_RELATIVE = float(np.float32(1.0e-6))


def build_chromosome(covariate: npt.NDArray[np.float64]) -> state.Regenie2MultiLinearChromosomeState:
    """Project a deterministic phenotype on an intercept and a single covariate."""
    sample_count = covariate.size
    design = jnp.asarray(np.column_stack((np.ones(sample_count), covariate)))
    phenotype = jnp.tile(jnp.asarray([1.0, 1.0, -1.0, -1.0]), sample_count // 4)[None, :]
    group = state.build_multi_linear_state(design, phenotype)
    return state.build_multi_linear_chromosome_state(group, jnp.zeros_like(phenotype))


@pytest.mark.parametrize(
    ("sample_count", "minimum", "relative"),
    [(SAMPLE_COUNT, NATIVE_MINIMUM, NATIVE_RELATIVE), (SAMPLE_COUNT, 1.0e-8, 1.0e-7), (576, 1.0e-8, 1.0e-6)],
)
@pytest.mark.parametrize("relative_offset", [-1.0e-10, 0.0, 1.0e-10, 1.0e-3])
def test_nearly_collinear_calls_respect_original_design(
    sample_count: int, minimum: float, relative: float, relative_offset: float
) -> None:
    """Resolve the decision from the exact binary64 inputs, including their rounding."""
    target = relative * (1.0 + relative_offset)
    gap = math.sqrt(2 * target / (1 - 2 * target))
    high, low = 1.0 + gap, 1.0 - gap
    if sample_count == 576 and relative_offset == 0.0:
        # Preserve the binary64 inputs of the V100 regression just above the cutoff.
        assert high == float.fromhex("0x1.005cae9712ef3p+0")
        assert low == float.fromhex("0x1.ff46a2d1da21ap-1")
    chromosome = build_chromosome(np.tile([-low, high, -high, low], sample_count // 4))
    dosages = jnp.tile(jnp.asarray([0.0, 1.0]), sample_count // 2)[None, :]
    # Removing the intercept leaves [-1, 1, -1, 1] / 2 in every block.
    # Its squared projection gives this exact residual-to-raw norm ratio.
    upper, lower = fractions.Fraction(high), fractions.Fraction(low)
    ratio = (upper - lower) ** 2 / (4 * (upper**2 + lower**2))
    expected = ratio > fractions.Fraction(relative)
    observed = score.compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs(
        chromosome_state=chromosome,
        genotype_matrix_by_variant=dosages,
        native_genotype_mean=jnp.asarray([0.5]),
        genotype_imputed_dosage_square_sum=jnp.asarray([sample_count / 2]),
        linear_minimum_variance=minimum,
        linear_relative_variance_tolerance=relative,
    )
    if not expected:
        for field in jax.tree.leaves(observed):
            assert bool(jnp.isnan(field[0, 0]))
        return

    # The phenotype and centered call span both balanced contrasts. Their
    # residuals after removing the covariate are proportional, so chi-square
    # equals the residual degrees of freedom under the score null.
    beta = float(-2 * (upper + lower) / (upper - lower))
    degrees_of_freedom = sample_count - 2
    standard_error = abs(beta) / math.sqrt(degrees_of_freedom)
    log_probability = -math.log10(math.erfc(math.sqrt(degrees_of_freedom / 2)))
    tests.numerical.assert_absolute_difference_less_than(
        observed.beta[0, 0], beta, tests.test_regenie2_linear.LINEAR_BETA_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.standard_error[0, 0],
        standard_error,
        tests.test_regenie2_linear.LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.chi_squared[0, 0], degrees_of_freedom, tests.test_regenie2_linear.LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.log10_p_value[0, 0],
        log_probability,
        tests.test_regenie2_linear.LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE,
    )


@pytest.mark.parametrize("numerator", [1, 255])
@pytest.mark.parametrize("relative_offset", [-1.0e-10, 1.0e-10])
def test_rare_packed_alleles_on_both_sides_of_variance_floor(numerator: int, relative_offset: float) -> None:
    """Use four carriers in either orientation at the absolute and relative floors."""
    carrier_count = 4
    noncarrier_count = SAMPLE_COUNT - carrier_count
    centered_square_sum = carrier_count * noncarrier_count / SAMPLE_COUNT
    dosage = numerator / 255.0
    threshold = max(NATIVE_MINIMUM / dosage**2, NATIVE_RELATIVE * carrier_count)
    target = threshold * (1.0 + relative_offset)
    # The perturbation is orthogonal to the intercept and carrier indicator.
    # Projecting the latter on their sum leaves C * D / (C + D), where
    # C and D are the centered indicator and perturbation squared norms.
    gap = math.sqrt(target * centered_square_sum / ((centered_square_sum - target) * noncarrier_count))
    covariate = np.concatenate((np.ones(carrier_count), np.tile([gap, gap, -gap, -gap], noncarrier_count // 4)))
    chromosome = build_chromosome(covariate)
    raw = np.zeros((2, SAMPLE_COUNT), dtype=np.uint32)
    raw[0, :carrier_count] = numerator
    raw[1] = 510 - raw[0]
    pairs = np.stack(((510 - raw) // 2, (510 - raw) % 2), axis=2).astype(np.uint8)
    result = score.compute_multi_linear_chunk_packed8(
        chromosome_state=chromosome,
        packed_probability_pairs_by_variant=jnp.asarray(pairs),
        native_genotype_mean=jnp.asarray(raw.sum(axis=1) / 255.0 / SAMPLE_COUNT),
        genotype_imputed_dosage_square_sum=jnp.asarray((raw**2).sum(axis=1) / 255.0**2),
        linear_minimum_variance=NATIVE_MINIMUM,
        linear_relative_variance_tolerance=NATIVE_RELATIVE,
    )
    if relative_offset < 0:
        for field in jax.tree.leaves(result):
            assert bool(jnp.all(jnp.isnan(field)))
        return
    for field in jax.tree.leaves(result):
        assert bool(jnp.all(jnp.isfinite(field)))
    assert float(result.beta[0, 0]) < 0 < float(result.beta[0, 1])


def test_constant_and_exactly_projected_rows_skip_boundary_solver() -> None:
    """Reject degenerate rows without invoking the exceptional solve for adjacent variants."""
    covered = np.tile([0.0, 1.0], SAMPLE_COUNT // 2)
    chromosome = build_chromosome(covered)
    ordinary = np.tile([0.0, 0.0, 1.0, 1.0], SAMPLE_COUNT // 4)
    matrix = jnp.asarray(
        np.vstack((np.zeros(SAMPLE_COUNT), np.ones(SAMPLE_COUNT), np.full(SAMPLE_COUNT, 2.0), covered, ordinary))
    )
    with jax.disable_jit(), unittest.mock.patch.object(jax.lax.linalg, "triangular_solve") as solver:
        observed = score.compute_regenie2_linear_chunk_trait_major_variant_major_core(
            chromosome_state=chromosome,
            genotype_matrix_by_variant=matrix,
            native_genotype_mean=jnp.mean(matrix, axis=1),
            genotype_imputed_dosage_square_sum=jnp.sum(matrix**2, axis=1),
            linear_minimum_variance=NATIVE_MINIMUM,
            linear_relative_variance_tolerance=NATIVE_RELATIVE,
        )
        solver.assert_not_called()
    for field in jax.tree.leaves(observed):
        np.testing.assert_array_equal(np.isnan(np.asarray(field)), [[True, True, True, True, False]])
