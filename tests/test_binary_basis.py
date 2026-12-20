"""Precision and sample identity of the shared binary nuisance basis."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import tests.numerical
from g.compute.regenie2_binary import state


def test_binary_basis_preserves_equal_rows_at_rounding_boundary() -> None:
    """Equal rows must stay equal even at the midpoint between two float32 values."""
    samples = np.arange(1024)
    first = 2.0 * ((samples // 4) % 2) - 1.0
    second = 2.0 * ((samples // 8) % 2) - 1.0
    # The first standardized predictor is within binary64 roundoff of
    # ±(1 + 2**-24) in two of the four cells. Rounding the Householder
    # vectors directly can split those cells across adjacent float32 values.
    mixed = 32.0 + first + 2.0**-24 * second
    design = np.column_stack([np.ones(samples.size), mixed, 16.0 + first])
    order = np.random.default_rng(270430).permutation(samples)
    shared = state.build_multi_binary_state(jnp.asarray(design[order]), jnp.zeros((1, samples.size)))
    basis = np.asarray(shared.covariate_matrix)[np.argsort(order)]
    for cell in range(4):
        members = basis[(samples // 4) % 4 == cell]
        np.testing.assert_array_equal(members, np.broadcast_to(members[0], members.shape))


@pytest.mark.parametrize("reverse_columns", [False, True])
def test_binary_basis_preserves_linear_combinations_in_original_units(*, reverse_columns: bool) -> None:
    """Resolve one small contrast involving five differently scaled predictors."""
    samples = np.arange(1024)
    factors = 2.0 * ((samples[:, None] >> np.arange(6)) % 2) - 1.0
    mixed = factors[:, :5] @ np.asarray([1.0, -2.0, 3.0, -1.0, 2.0]) + 2.0**-37 * factors[:, 5]
    scales = np.exp2([0.0, -2.0, 4.0, -6.0, 8.0])
    predictors = (factors[:, :5] + np.asarray([16.0, -16.0, 16.0, -16.0, 16.0])) * scales
    columns = np.column_stack([predictors, mixed + 32.0])
    if reverse_columns:
        columns = columns[:, ::-1]
    intercept = np.ones(samples.size)
    design = np.column_stack([intercept, columns])
    shared = state.build_multi_binary_state(jnp.asarray(design), jnp.zeros((1, samples.size)))

    # Every independent sign combination occurs equally often. The exact
    # projection on the known span is reference @ reference.T / sample_count.
    reference = np.column_stack([intercept, factors])
    basis = np.asarray(shared.covariate_matrix, dtype=np.float64)
    projected = reference @ (reference.T @ basis / samples.size)
    # Each column has unit RMS. A single float32 rounding can introduce
    # at most half an ulp at unit scale in its relative Euclidean norm.
    root_mean_square = np.sqrt(np.mean((basis - projected) ** 2, axis=0))
    assert np.all(root_mean_square < np.finfo(np.float32).eps)
    np.testing.assert_array_equal(basis[:, 0], intercept)
    tests.numerical.assert_absolute_difference_less_than(
        basis.T @ basis / samples.size, np.eye(basis.shape[1]), 2.0 * float(np.finfo(np.float32).eps)
    )
