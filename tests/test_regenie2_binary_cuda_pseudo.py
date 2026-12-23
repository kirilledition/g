"""Precision and shape contracts for the compact Firth pseudo-logistic update."""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from g.compute.regenie2_binary.firth import cuda_components, scalar_approx


def test_compact_pseudo_batch_contract() -> None:
    """Check all result shapes and reject malformed inputs before dispatch, even on CPU."""
    samples = jax.ShapeDtypeStruct((2, 3, 64), np.float64)
    masks = jax.ShapeDtypeStruct(samples.shape, np.bool_)
    lanes = jax.ShapeDtypeStruct((2, 3), np.float64)
    budgets = jax.ShapeDtypeStruct(lanes.shape, np.int32)
    flags = jax.ShapeDtypeStruct(lanes.shape, np.bool_)
    operands = {
        "genotype_vector": samples,
        "active_sample_mask": masks,
        "offset_vector": samples,
        "phenotype_vector": samples,
        "score_adjustment": lanes,
        "initial_score": lanes,
        "initial_genotype_information": lanes,
        "initial_beta": lanes,
        "tolerance": lanes,
        "maximum_iterations": budgets,
        "maximum_step_size": lanes,
    }
    result = jax.eval_shape(cuda_components.fit_compact_pseudo_logistic_step, **operands)
    for output in jax.tree.leaves(result):
        assert output.shape == lanes.shape
    for value in (result.beta, result.score, result.genotype_information, result.previous_step_size):
        assert value.dtype == lanes.dtype
    assert result.iteration_count.dtype == budgets.dtype
    assert result.converged.dtype == result.failed.dtype == flags.dtype

    malformed = {
        "genotype_vector": jax.ShapeDtypeStruct((2, 3, 63), np.float64),
        "offset_vector": jax.ShapeDtypeStruct(samples.shape, np.float32),
        "active_sample_mask": jax.ShapeDtypeStruct(samples.shape, np.int32),
        "initial_score": jax.ShapeDtypeStruct((2, 3, 1), np.float64),
        "maximum_iterations": jax.ShapeDtypeStruct((2,), np.int32),
    }
    for field, invalid in malformed.items():
        with pytest.raises(ValueError):
            jax.eval_shape(cuda_components.fit_compact_pseudo_logistic_step, **(operands | {field: invalid}))


def build_compact_operands(*, hard_calls: bool) -> dict[str, jax.Array]:
    """Mix randomized production-size batches with fixed stopping and rollback cases."""
    generator = np.random.default_rng(75261)
    batch_size = 512
    shape = (batch_size, 64)
    genotype = (
        generator.integers(1, 3, shape).astype(np.float64) if hard_calls else generator.uniform(0.5, 2.0, size=shape)
    )
    phenotype = generator.integers(0, 2, shape).astype(np.float64)
    offset = generator.normal(0.0, 1.4, size=shape)
    active = np.arange(64) < generator.integers(1, 65, size=(batch_size, 1))
    beta = generator.normal(0.0, 0.5, size=batch_size)
    budget = generator.choice(np.array([0, 1, 2, 3, 30, 30, 30, 30], dtype=np.int32), size=batch_size)

    genotype[:19] = 1.0
    beta[:19] = 0.0
    offset[:19] = 0.0
    phenotype[:19] = np.arange(64) % 2
    budget[:16] = 30
    active[:19] = True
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
    return {
        "genotype_vector": jnp.asarray(genotype),
        "active_sample_mask": jnp.asarray(active),
        "offset_vector": jnp.asarray(offset),
        "phenotype_vector": jnp.asarray(phenotype),
        "score_adjustment": jnp.asarray(adjustment),
        "initial_score": jnp.asarray(score),
        "initial_genotype_information": jnp.asarray(information),
        "initial_beta": jnp.asarray(beta),
        "tolerance": jnp.full(batch_size, 1.0e-8),
        "maximum_iterations": jnp.asarray(budget),
        "maximum_step_size": jnp.full(batch_size, 5.0),
    }


@pytest.mark.skipif(
    os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_FIRTH") != "1",
    reason="Native CUDA cases require initialized Firth FFI targets in this process.",
)
@pytest.mark.parametrize("hard_calls", [True, False], ids=["hard-calls", "dosages"])
def test_compact_pseudo_matches_jax_decisions_and_state(*, hard_calls: bool) -> None:
    """Detect FP32 rounding changes that alter convergence, rollback, or the Newton fallback."""
    operands = build_compact_operands(hard_calls=hard_calls)
    expected = jax.device_get(jax.jit(jax.vmap(scalar_approx.fit_scalar_pseudo_logistic_step))(**operands))
    actual = jax.device_get(jax.jit(jax.vmap(cuda_components.fit_compact_pseudo_logistic_step))(**operands))

    np.testing.assert_array_equal(actual.iteration_count[:8], [0, 1, 1, 1, 1, 2, 1, 1])
    np.testing.assert_array_equal(actual.failed[:8], [False, True, True, True, False, True, True, False])
    assert actual.converged[4]
    assert actual.beta[5] == 1.0e-5 / 16
    assert actual.beta[7] == 5.0
    assert not actual.converged[15]
    np.testing.assert_array_equal(actual.iteration_count, expected.iteration_count, strict=True)
    np.testing.assert_array_equal(actual.converged, expected.converged, strict=True)
    np.testing.assert_array_equal(actual.failed, expected.failed, strict=True)
    np.testing.assert_array_equal(actual.beta, expected.beta, strict=True)
    np.testing.assert_array_equal(actual.score, expected.score, strict=True)
    np.testing.assert_array_equal(actual.genotype_information, expected.genotype_information, strict=True)
    np.testing.assert_array_equal(actual.previous_step_size, expected.previous_step_size, strict=True)
