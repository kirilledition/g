"""Regression tests for short quantitative chunks and extreme normal tails."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

import tests.numerical
from g.compute.regenie2_linear import score, state


def evaluate_quantitative_chunk(
    chromosome: state.Regenie2MultiLinearChromosomeState,
    dosages: npt.NDArray[np.float64],
) -> score.Regenie2MultiLinearChunkResult:
    """Evaluate a dense block with the production binary32-configured variance floors."""
    return score.compute_regenie2_linear_chunk_trait_major_variant_major_donating_inputs(
        chromosome_state=chromosome,
        genotype_matrix_by_variant=jnp.asarray(dosages),
        native_genotype_mean=jnp.asarray(dosages.mean(axis=1)),
        genotype_imputed_dosage_square_sum=jnp.asarray(np.sum(dosages**2, axis=1)),
        linear_minimum_variance=float(np.float32(1.0e-8)),
        linear_relative_variance_tolerance=float(np.float32(1.0e-6)),
    )


def test_single_marker_chunk_preserves_panel_bits() -> None:
    """Check one-marker and other short chunks under changed panel size and order."""
    sample_count = 701
    random = np.random.default_rng(29519232)
    design = np.column_stack([np.ones(sample_count), random.normal(size=(sample_count, 2))])
    phenotypes = random.normal(size=(8, sample_count))
    predictions = random.normal(size=(8, sample_count))
    dosages = random.uniform(0.0, 2.0, size=(8, sample_count))

    def evaluate(order: list[int]) -> list[npt.NDArray[np.uint64]]:
        group = state.build_multi_linear_state(jnp.asarray(design), jnp.asarray(phenotypes[order]))
        chromosome = state.build_multi_linear_chromosome_state(group, jnp.asarray(predictions[order]))
        target = order.index(0)
        chunks = [dosages[index : index + 1] for index in range(len(dosages))]
        chunks.extend([dosages[:2], dosages[:3], dosages[:4], dosages[:7]])
        recorded: list[npt.NDArray[np.uint64]] = []
        for chunk in chunks:
            result = evaluate_quantitative_chunk(chromosome, chunk)
            for field in (result.beta, result.standard_error, result.chi_squared, result.log10_p_value):
                values = np.asarray(field)[target]
                assert values.dtype == np.float64 and np.isfinite(values).all()
                recorded.append(values.view(np.uint64))
        return recorded

    single = evaluate([0])
    for order in ([0, 1], [1, 0], [3, 2, 1, 0], [6, 7, 4, 5, 0, 2, 1, 3]):
        for actual, reference in zip(evaluate(order), single, strict=True):
            np.testing.assert_array_equal(actual, reference, strict=True, err_msg=str(order))


def test_quantitative_log_tail_matches_erfc() -> None:
    """Compare reported probabilities across the normal tail transition and beyond."""
    sample_count = 2048
    phenotype = np.tile([-1.0, 1.0], sample_count // 2)
    orthogonal = np.tile([-1.0, -1.0, 1.0, 1.0], sample_count // 4)
    target_statistics = np.asarray([399.99, 400.0, 400.01, 420.0, 520.0, 600.0, 800.0, 1000.0, 1400.0])
    # Orthogonal, zero-mean contrasts give chi-square = (N - 1) times squared correlation.
    correlations = np.sqrt(target_statistics[:, None] / (sample_count - 1))
    dosages = 1.0 + 0.4 * (correlations * phenotype + np.sqrt(1.0 - correlations**2) * orthogonal)
    group = state.build_multi_linear_state(jnp.ones((sample_count, 1)), jnp.asarray(phenotype[None, :]))
    chromosome = state.build_multi_linear_chromosome_state(group, jnp.zeros((1, sample_count)))
    statistics = evaluate_quantitative_chunk(chromosome, dosages)
    observed = np.asarray(statistics.chi_squared)[0]
    tests.numerical.assert_absolute_difference_less_than(observed, target_statistics, 2.0e-10)
    reference = np.asarray([-math.log10(math.erfc(math.sqrt(value / 2.0))) for value in observed])
    tests.numerical.assert_absolute_difference_less_than(np.asarray(statistics.log10_p_value)[0], reference, 2.0e-10)
