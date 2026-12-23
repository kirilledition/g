"""Precision and shape contracts for the native Firth solvers."""

from __future__ import annotations

import dataclasses
import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from g.compute.regenie2_binary.firth import cuda_components, scalar_approx
from g.compute.regenie2_binary.firth import types as firth_types


def build_solver_state(
    *, hard_calls: bool, seed: int, sample_count: int
) -> firth_types.ScalarApproximateFirthInitialState:
    """Mix production-size lanes with fixed convergence, clipping and rollback cases."""
    generator = np.random.default_rng(seed)
    batch_size = 512
    shape = (batch_size, sample_count)
    genotype = (
        generator.integers(1, 3, shape).astype(np.float64) if hard_calls else generator.uniform(0.5, 2.0, size=shape)
    )
    phenotype = generator.integers(0, 2, shape).astype(np.float64)
    offset = generator.normal(0.0, 1.4, size=shape)
    active = np.arange(sample_count) < generator.integers(1, sample_count + 1, size=(batch_size, 1))
    beta = generator.normal(0.0, 0.5, size=batch_size)
    budget = generator.choice(np.array([0, 1, 2, 3, 30, 30, 30, 30], dtype=np.int32), size=batch_size)

    genotype[:19] = 1.0
    beta[:19] = 0.0
    offset[:19] = 0.0
    phenotype[:19] = np.arange(sample_count) % 2
    budget[:16] = 30
    active[:19] = np.arange(sample_count) < 64
    probability = 1 / (1 + np.exp(-(offset + beta[:, None] * genotype)))
    diagonal = np.where(active, genotype * genotype * probability * (1 - probability), 0.0)
    information = diagonal.sum(axis=1)
    adjustment = (genotype * diagonal * (0.5 - probability)).sum(axis=1) / information
    score = np.where(active, genotype * (phenotype - probability), 0.0).sum(axis=1) + adjustment

    # Start from balanced lanes, perturb individual inputs after computing the trusted state.
    budget[0] = 0
    score[0] = np.nan
    active[1] = False
    genotype[2, 0] = np.nan
    offset[3] = 120.0
    # Lane 4 converges immediately. Lane 5 must roll back its increasing second step.
    phenotype[5] = 1.0
    score[5] = 1.0e-5
    information[6] = 0.0
    score[7] = 1000.0
    budget[7] = 1
    score[8] = np.inf
    beta[9] = np.nan
    active[10, 0] = False
    offset[10, 0] = np.nan
    phenotype[10, 0] = np.nan
    active[11, 0] = False
    genotype[11, 0] = np.inf
    budget[12] = -1
    score[13] = np.nan
    offset[14] = -120.0
    adjustment[15] = 1.0e-8
    budget[15] = 1
    # Information is exactly 16. Exercise the two neighboring FP64 values
    # and the exact tie at the step limit before any further iteration.
    score[16:19] = [np.nextafter(80.0, 0.0), 80.0, np.nextafter(80.0, np.inf)]
    budget[16:19] = 1
    outer_budget = generator.choice(np.array([1, 2, 14, 15, 30, 30, 30], dtype=np.int32), size=batch_size)
    outer_budget[:19] = 2
    outer_budget[7] = 1
    outer_budget[16:19] = 1
    outer_budget[19:21] = [0, -1]
    initial_valid = np.ones(batch_size, dtype=np.bool_)
    initial_valid[21] = False
    limits = np.full(batch_size, 5.0)
    limits[22:26] = [0.01, 0.0, np.inf, np.nan]
    # Two identical single carriers reach the slow-convergence check with
    # a change greater than 0.1 on step 14. Only the second starts step 15.
    active[26:28] = np.arange(sample_count) == 0
    genotype[26:28] = phenotype[26:28] = 1.0
    offset[26:28] = beta[26:28] = adjustment[26:28] = 0.0
    information[26:28] = limits[26:28] = 0.25
    score[26:28] = 0.5
    budget[26:28] = 1
    outer_budget[26:28] = [14, 15]
    # Dense step scaling uses the reciprocal of the compile-time limit.
    # The resulting 6 / (6 * 0.2) is one ULP below the dynamic result.
    score[28:30] = [6.0, 21.0]
    information[28:30] = [1.0, 3.0]
    beta[28:30] = 0.0
    budget[28:30] = 1
    outer_budget[28:30] = 1
    deviance = np.full(batch_size, 17.0)
    deviance[28:30] = 1.0e12  # Newton accepts both clipped proposals.
    return firth_types.ScalarApproximateFirthInitialState(
        genotype_vector=jnp.asarray(genotype),
        active_sample_mask=jnp.asarray(active),
        offset_vector=jnp.asarray(offset),
        phenotype_vector=jnp.asarray(phenotype),
        components=firth_types.ScalarFirthComponents(
            score_adjustment=jnp.asarray(adjustment),
            score=jnp.asarray(score),
            genotype_information=jnp.asarray(information),
            penalized_deviance=jnp.asarray(deviance),
            valid=jnp.asarray(initial_valid),
        ),
        beta=jnp.asarray(beta),
        non_active_deviance=jnp.linspace(0.0, 300.0, batch_size, dtype=jnp.float64),
        deviance_null=jnp.full(batch_size, 320.0, dtype=jnp.float64),
        solver_parameters=firth_types.ScalarApproximateFirthSolverParameters(
            tolerance=jnp.full(batch_size, 1.0e-8, dtype=jnp.float64),
            minimum_variance=jnp.full(batch_size, 1.0e-12, dtype=jnp.float64),
            maximum_step_size=jnp.asarray(limits),
            pseudo_maximum_iterations=jnp.asarray(outer_budget),
            pseudo_inner_maximum_iterations=jnp.asarray(budget),
            newton_raphson_maximum_iterations=jnp.asarray(budget),
            line_search_maximum_attempts=jnp.asarray(budget),
            use_cuda_components=True,
            compact_carriers=sample_count == 64,
        ),
    )


def test_compact_pseudo_batch_contract() -> None:
    """Check typed results and malformed operands without launching CUDA."""
    initial = build_solver_state(sample_count=64, hard_calls=True, seed=7)
    batch = jax.tree.map(lambda value: jnp.stack([value[:3]] * 2), initial)
    solve = functools.partial(cuda_components.solve_firth, newton=False)
    result = jax.eval_shape(solve, batch)
    for output in jax.tree.leaves(result):
        assert output.shape == (2, 3)
    for value in (result.beta, result.genotype_information, result.penalized_deviance):
        assert value.dtype == np.float64
    assert result.converged.dtype == result.failed.dtype == np.bool_
    for invalid in (
        dataclasses.replace(batch, genotype_vector=batch.genotype_vector[..., :-1]),
        dataclasses.replace(batch, offset_vector=batch.offset_vector.astype(jnp.float32)),
        dataclasses.replace(batch, active_sample_mask=batch.active_sample_mask.astype(jnp.int32)),
        dataclasses.replace(batch, components=dataclasses.replace(batch.components, score=batch.components.score[:1])),
        dataclasses.replace(batch, components=dataclasses.replace(batch.components, valid=batch.components.valid[:1])),
        dataclasses.replace(
            batch,
            solver_parameters=dataclasses.replace(
                batch.solver_parameters,
                pseudo_maximum_iterations=batch.solver_parameters.pseudo_maximum_iterations[:1],
            ),
        ),
    ):
        with pytest.raises(ValueError):
            jax.eval_shape(solve, invalid)


@pytest.mark.skipif(
    os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_FIRTH") != "1",
    reason="Native CUDA cases require initialized Firth FFI targets in this process.",
)
@pytest.mark.parametrize("hard_calls", [True, False], ids=["hard-calls", "dosages"])
def test_compact_pseudo_matches_jax_decisions_and_state(*, hard_calls: bool) -> None:
    """Compare the fused solver with both JAX loops and the general CUDA component reduction."""
    initial = build_solver_state(sample_count=64, hard_calls=hard_calls, seed=75261)
    expected = jax.device_get(jax.jit(jax.vmap(scalar_approx.run_pseudo_firth_iterations))(initial))
    actual = jax.device_get(jax.jit(jax.vmap(functools.partial(cuda_components.solve_firth, newton=False)))(initial))

    assert actual.converged[4]
    assert actual.failed[5]
    assert actual.beta[5] == 0.0
    assert actual.beta[7] == 5.0
    assert not actual.converged[7]
    assert actual.failed[21]
    assert not actual.converged[26:28].any()
    assert not actual.failed[26]
    assert actual.failed[27]
    assert actual.beta[26] == actual.beta[27]
    np.testing.assert_array_equal(actual.beta[19:22], np.asarray(initial.beta)[19:22], strict=True)
    np.testing.assert_array_equal(actual.converged, expected.converged, strict=True)
    np.testing.assert_array_equal(actual.failed, expected.failed, strict=True)
    np.testing.assert_array_equal(actual.beta, expected.beta, strict=True)
    np.testing.assert_array_equal(actual.genotype_information, expected.genotype_information, strict=True)
    np.testing.assert_array_equal(actual.penalized_deviance, expected.penalized_deviance, strict=True)


def evaluate_firth_iterations(
    initial: firth_types.ScalarApproximateFirthInitialState,
    *,
    newton: bool,
    native: bool,
) -> firth_types.ScalarFirthOutcome:
    """Keep the step limit static for the dense reference, as in the production JIT."""
    if initial.genotype_vector.shape[-1] != 64:
        initial = dataclasses.replace(
            initial,
            solver_parameters=dataclasses.replace(
                initial.solver_parameters, maximum_step_size=jnp.asarray(5.0, dtype=jnp.float64)
            ),
        )
    if native:
        return cuda_components.solve_firth(initial, newton=newton)
    if newton:
        return scalar_approx.run_newton_firth_iterations(initial)
    return scalar_approx.run_pseudo_firth_iterations(initial)


@pytest.mark.skipif(
    os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_FIRTH") != "1",
    reason="Native CUDA cases require initialized Firth FFI targets in this process.",
)
@pytest.mark.parametrize("sample_count", [64, 129, 2502, 2504, 4097, 16384])
@pytest.mark.parametrize("newton", [True, False])
def test_cuda_firth_iterations_match_jax(sample_count: int, *, newton: bool) -> None:
    """Compare both solvers at vectorization and reduction boundaries."""
    initial = build_solver_state(hard_calls=False, seed=6546, sample_count=sample_count)
    reference = functools.partial(evaluate_firth_iterations, newton=newton, native=False)
    candidate = functools.partial(evaluate_firth_iterations, newton=newton, native=True)
    expected = jax.device_get(jax.jit(jax.vmap(reference))(initial))
    actual = jax.device_get(jax.jit(jax.vmap(candidate))(initial))
    if sample_count != 64:
        assert actual.beta[28] == np.nextafter(5.0, 0.0)
        assert actual.beta[29] == 5.0
    for observed, trusted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(observed, trusted, strict=True)
