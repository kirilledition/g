"""Correctness tests for scalar approximate-Firth primitives."""

from __future__ import annotations

import dataclasses
import functools
import math
import os
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

import tests.numerical
from g.compute.regenie2_binary import candidates as regenie2_binary_candidates
from g.compute.regenie2_binary import config as regenie2_binary_config
from g.compute.regenie2_binary import logistic as regenie2_binary_logistic
from g.compute.regenie2_binary.firth import cuda_components as regenie2_binary_firth_cuda_components
from g.compute.regenie2_binary.firth import scalar_approx as regenie2_binary_firth_scalar_approx
from g.compute.regenie2_binary.firth import types as regenie2_binary_firth_types
from g.compute.regenie2_binary.firth.batch import compute as regenie2_binary_firth_batch_compute


@dataclass(frozen=True)
class ScalarFirthFixture:
    """Deterministic scalar approximate-Firth operands."""

    phenotype_vector: npt.NDArray[np.float64]
    genotype_vector: npt.NDArray[np.float64]
    offset_vector: npt.NDArray[np.float64]
    active_sample_mask: npt.NDArray[np.bool_]
    non_active_deviance: float
    beta: float


@dataclass(frozen=True)
class ScalarFirthComponentReference:
    """Independent scalar Firth component values."""

    genotype_information: float
    score_adjustment: float
    penalized_deviance: float
    score: float


@dataclass(frozen=True)
class IndependentPseudoFirthResult:
    """Independent upstream-style pseudo-Firth recurrence result."""

    beta: float
    standard_error: float
    chi_squared: float
    outer_iteration_count: int


def build_scalar_firth_fixture() -> ScalarFirthFixture:
    """Build a well-conditioned lane with one inactive sample."""
    return ScalarFirthFixture(
        phenotype_vector=np.asarray([0.0, 1.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float64),
        genotype_vector=np.asarray([0.2, 1.1, 0.5, 1.8, 1.3, 0.7], dtype=np.float64),
        offset_vector=np.asarray([-0.2, 0.1, -0.1, 0.3, 0.2, -0.05], dtype=np.float64),
        active_sample_mask=np.asarray([True, True, True, True, False, True], dtype=np.bool_),
        non_active_deviance=0.7,
        beta=0.4,
    )


def build_binary_chunk_config() -> regenie2_binary_config.BinaryChunkConfig:
    """Build a small but production-shaped scalar solver policy."""
    return regenie2_binary_config.BinaryChunkConfig(
        numerical=regenie2_binary_config.BinaryNumericalConfig(
            minimum_probability=1.0e-7,
            minimum_variance=1.0e-10,
            relative_variance_tolerance=1.0e-7,
        ),
        firth_candidate=regenie2_binary_config.FirthCandidateConfig(
            batch_size=4,
            candidate_capacity=8,
        ),
        approximate_firth=regenie2_binary_config.ApproximateFirthConfig(
            maximum_iterations=30,
            gradient_tolerance=1.0e-8,
            maximum_step_size=5.0,
            pseudo_maximum_iterations=20,
            pseudo_inner_maximum_iterations=30,
            line_search_maximum_attempts=20,
            sparse_carrier_dosage_threshold=0.5,
            use_cuda_components=False,
        ),
    )


def compute_scalar_firth_component_reference(
    fixture: ScalarFirthFixture,
) -> ScalarFirthComponentReference:
    """Evaluate the scalar penalized likelihood and adjusted score in NumPy."""
    linear_predictor = fixture.offset_vector + fixture.genotype_vector * fixture.beta
    probability = np.reciprocal(1.0 + np.exp(-linear_predictor))
    weight = probability * (1.0 - probability)
    active_weight = np.where(fixture.active_sample_mask, weight, 0.0)
    information_diagonal = fixture.genotype_vector**2 * active_weight
    genotype_information = float(np.sum(information_diagonal))
    negative_log_likelihood = -np.where(
        fixture.phenotype_vector > 0.5,
        np.log(probability),
        np.log1p(-probability),
    )
    active_deviance = 2.0 * np.sum(np.where(fixture.active_sample_mask, negative_log_likelihood, 0.0))
    score_adjustment = float(
        np.sum(
            np.where(
                fixture.active_sample_mask,
                fixture.genotype_vector * information_diagonal * (0.5 - probability),
                0.0,
            )
        )
        / genotype_information
    )
    score = float(
        np.sum(
            np.where(
                fixture.active_sample_mask,
                fixture.genotype_vector * (fixture.phenotype_vector - probability),
                0.0,
            )
        )
        + score_adjustment
    )
    return ScalarFirthComponentReference(
        genotype_information=genotype_information,
        score_adjustment=score_adjustment,
        penalized_deviance=fixture.non_active_deviance + active_deviance - math.log(genotype_information),
        score=score,
    )


def compute_fixture_components(
    fixture: ScalarFirthFixture,
) -> regenie2_binary_firth_types.ScalarFirthComponents:
    """Evaluate the production pure-JAX scalar component path."""
    return regenie2_binary_firth_scalar_approx.compute_scalar_firth_components_with_minimum_variance(
        phenotype_vector=jnp.asarray(fixture.phenotype_vector),
        genotype_vector=jnp.asarray(fixture.genotype_vector),
        offset_vector=jnp.asarray(fixture.offset_vector),
        active_sample_mask=jnp.asarray(fixture.active_sample_mask),
        non_active_deviance=jnp.asarray(fixture.non_active_deviance),
        beta=jnp.asarray(fixture.beta),
        minimum_variance=jnp.asarray(1.0e-10),
        use_cuda_components=False,
    )


def test_scalar_firth_components_match_independent_numpy_formula() -> None:
    """Validate information, adjustment, penalized deviance, and score together."""
    fixture = build_scalar_firth_fixture()
    reference = compute_scalar_firth_component_reference(fixture)

    observed = compute_fixture_components(fixture)

    tests.numerical.assert_absolute_difference_less_than(
        observed.genotype_information,
        reference.genotype_information,
        1.0e-12,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.score_adjustment,
        reference.score_adjustment,
        1.0e-12,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.penalized_deviance,
        reference.penalized_deviance,
        1.0e-12,
    )
    tests.numerical.assert_absolute_difference_less_than(observed.score, reference.score, 1.0e-12)
    assert bool(np.asarray(observed.valid))


def test_scalar_firth_rejects_zero_genotype_information() -> None:
    """Reject a collinear or empty scalar genotype lane."""
    observed = regenie2_binary_firth_scalar_approx.compute_scalar_firth_components_with_minimum_variance(
        phenotype_vector=jnp.asarray([0.0, 1.0, 0.0, 1.0], dtype=jnp.float64),
        genotype_vector=jnp.zeros((4,), dtype=jnp.float64),
        offset_vector=jnp.zeros((4,), dtype=jnp.float64),
        active_sample_mask=jnp.ones((4,), dtype=jnp.bool_),
        non_active_deviance=jnp.asarray(0.0, dtype=jnp.float64),
        beta=jnp.asarray(0.0, dtype=jnp.float64),
        minimum_variance=jnp.asarray(1.0e-10, dtype=jnp.float64),
        use_cuda_components=False,
    )

    assert not bool(np.asarray(observed.valid))
    assert float(np.asarray(observed.genotype_information)) == 0.0


def test_scalar_solver_parameter_budget_is_split_between_pseudo_and_newton() -> None:
    """Keep the total configured budget bounded across both solver phases."""
    observed = regenie2_binary_firth_scalar_approx.build_scalar_approximate_firth_solver_parameters(
        build_binary_chunk_config()
    )

    assert int(np.asarray(observed.pseudo_maximum_iterations)) == 15
    assert int(np.asarray(observed.newton_raphson_maximum_iterations)) == 15
    assert int(np.asarray(observed.pseudo_inner_maximum_iterations)) == 30
    assert int(np.asarray(observed.line_search_maximum_attempts)) == 20
    assert not observed.use_cuda_components


@pytest.mark.parametrize(
    ("maximum_iterations", "dense_cap", "dense_budget", "sparse_budget"),
    [(250, 50, 50, 125), (39, 7, 7, 19), (39, 25, 19, 19)],
)
def test_pseudo_budget_is_selected_per_candidate(
    maximum_iterations: int, dense_cap: int, dense_budget: int, sparse_budget: int
) -> None:
    """Keep the dense cap local to dense fits even in a mixed full-width batch."""
    config = build_binary_chunk_config()
    config = dataclasses.replace(
        config,
        approximate_firth=dataclasses.replace(
            config.approximate_firth, maximum_iterations=maximum_iterations, pseudo_maximum_iterations=dense_cap
        ),
    )
    solver = regenie2_binary_firth_scalar_approx
    parameters = solver.build_scalar_approximate_firth_solver_parameters(config)
    phenotype = jnp.arange(130) % 2
    genotype = jnp.asarray(jnp.arange(130) < 65, dtype=jnp.float64)
    offset = jnp.zeros_like(genotype)
    null_deviance = jnp.asarray(2.0 * phenotype.size * math.log(2.0))

    def initialize(sparse: jax.Array) -> regenie2_binary_firth_types.ScalarApproximateFirthInitialState:
        return solver.initialize_single_variant_regenie_approximate_firth(
            phenotype_vector=phenotype,
            genotype_vector=genotype,
            offset_vector=offset,
            carrier_sample_mask=genotype > 0,
            full_null_deviance=null_deviance,
            sparse_correction=sparse,
            solver_parameters=parameters,
        )

    mixed = jax.vmap(initialize)(jnp.asarray([False, True])).solver_parameters
    compact = solver.initialize_compact_carrier_regenie_approximate_firth(
        phenotype_vector=phenotype[:64],
        genotype_vector=genotype[:64],
        offset_vector=offset[:64],
        active_carrier_slot_mask=genotype[:64] > 0,
        full_null_deviance=null_deviance,
        solver_parameters=parameters,
    ).solver_parameters
    np.testing.assert_array_equal(
        np.asarray(mixed.pseudo_maximum_iterations),
        np.asarray([dense_budget, sparse_budget], dtype=np.int32),
        strict=True,
    )
    np.testing.assert_array_equal(mixed.newton_raphson_maximum_iterations, [sparse_budget, sparse_budget])
    assert compact.compact_carriers
    assert int(np.asarray(compact.pseudo_maximum_iterations)) == sparse_budget
    assert int(np.asarray(compact.newton_raphson_maximum_iterations)) == sparse_budget


def fit_independent_sparse_pseudo_firth(fixture: ScalarFirthFixture) -> IndependentPseudoFirthResult:
    """Evaluate the packaged sparse pseudo-Firth recurrence independently in NumPy."""
    beta = 0.0
    components = compute_scalar_firth_component_reference(fixture)
    null_deviance = components.penalized_deviance
    active = fixture.active_sample_mask
    genotype = fixture.genotype_vector[active].astype(np.float32)
    phenotype = fixture.phenotype_vector[active].astype(np.float32)
    offset = fixture.offset_vector[active].astype(np.float32)
    beta_iteration_14 = 0.0
    for outer_iteration in range(1, 126):
        if outer_iteration >= 2 and abs(components.score) < 2.5e-4:
            return IndependentPseudoFirthResult(
                beta=beta,
                standard_error=math.sqrt(1.0 / components.genotype_information),
                chi_squared=null_deviance - components.penalized_deviance,
                outer_iteration_count=outer_iteration,
            )
        if outer_iteration == 14:
            beta_iteration_14 = beta
        if outer_iteration == 15:
            assert abs(beta - beta_iteration_14) <= 0.1
        score = components.score
        information = components.genotype_information
        previous_step_size = math.inf
        for _ in range(25):
            step = score / information
            assert abs(step) <= previous_step_size
            previous_step_size = abs(step)
            beta += step / max(abs(step) / 5.0, 1.0)
            probability = np.reciprocal(np.float32(1.0) + np.exp(-(offset + genotype * np.float32(beta))))
            score = float(np.sum(genotype * (phenotype - probability), dtype=np.float64)) + components.score_adjustment
            weight = probability * (np.float32(1.0) - probability)
            information = float(np.sum(genotype * genotype * weight, dtype=np.float64))
            if abs(score) < 2.5e-4:
                break
        components = compute_scalar_firth_component_reference(dataclasses.replace(fixture, beta=beta))
    raise AssertionError("Sparse reference failed to converge within its 125 iterations.")


def test_sparse_dispatch_uses_uncapped_budget_at_compact_boundary() -> None:
    """Check 64 compact and 65 masked carriers that converge only beyond the dense cap."""
    sample_count = 130
    carrier_counts = np.asarray([64, 65])
    assert regenie2_binary_firth_batch_compute.SPARSE_FIRTH_CARRIER_CAPACITY == 64
    carriers = np.arange(sample_count)[None, :] < carrier_counts[:, None]
    dosages = np.where(carriers, 0.75, 0.0)
    np.testing.assert_array_equal(dosages.sum(axis=1), [48.0, 48.75])
    phenotype = np.zeros(sample_count, dtype=np.float64)
    phenotype[1:65] = np.arange(1, 65) % 2
    offset = np.full(sample_count, -1.0, dtype=np.float64)
    # A low-weight first sample makes the carrier-only recurrence converge slowly.
    square_root_weight = np.full(sample_count, 0.5, dtype=np.float64)
    square_root_weight[0] = 0.001
    leading_projection = -0.00428205128205128
    projection = np.full(sample_count, math.sqrt((1.0 - leading_projection**2) / (sample_count - 1)))
    projection[0] = leading_projection
    weighted = dosages * square_root_weight
    residuals = (weighted - np.outer(weighted @ projection, projection)) / square_root_weight
    null_deviances = 2.0 * (np.logaddexp(0.0, offset) - phenotype * offset)
    full_null_deviance = jnp.asarray(null_deviances.sum())
    config = build_binary_chunk_config()
    config = dataclasses.replace(
        config,
        approximate_firth=dataclasses.replace(
            config.approximate_firth,
            maximum_iterations=250,
            pseudo_maximum_iterations=50,
            pseudo_inner_maximum_iterations=25,
            gradient_tolerance=2.5e-4,
        ),
    )
    candidates = regenie2_binary_candidates.ScalarFirthCandidateBatchInputs(
        lanes=regenie2_binary_candidates.FirthCandidateLaneInputs(
            flat_trait_indices=jnp.zeros(2, dtype=jnp.int32),
            flat_variant_indices=jnp.arange(2, dtype=jnp.int32),
            flat_active_mask=jnp.ones(2, dtype=jnp.bool_),
            phenotype_matrix=jnp.asarray(phenotype[None, :]),
        ),
        genotype_matrix_by_variant=jnp.asarray(residuals),
        carrier_sample_mask=jnp.asarray(carriers),
        genotype_flip_mask=jnp.zeros(2, dtype=jnp.bool_),
        sparse_correction_mask=jnp.ones(2, dtype=jnp.bool_),
        null_firth_offset_matrix=jnp.asarray(offset[None, :]),
        full_null_deviance=jnp.broadcast_to(full_null_deviance, (2,)),
        null_failed_mask=jnp.zeros(2, dtype=jnp.bool_),
    )
    observed = regenie2_binary_firth_batch_compute.compute_scalar_firth_multi_variantwise_fixed_batches(
        candidate_inputs=candidates,
        fallback_count=jnp.asarray(2, dtype=jnp.int32),
        firth_batch_size=1,
        kernel_config=config,
    )
    solver = regenie2_binary_firth_scalar_approx
    parameters = solver.build_scalar_approximate_firth_solver_parameters(config)
    for variant_index, active in enumerate(carriers):
        fixture = ScalarFirthFixture(
            phenotype_vector=phenotype,
            genotype_vector=residuals[variant_index],
            offset_vector=offset,
            active_sample_mask=np.asarray(active),
            non_active_deviance=float(null_deviances[~active].sum()),
            beta=0.0,
        )
        reference = fit_independent_sparse_pseudo_firth(fixture)
        assert 50 < reference.outer_iteration_count <= 125
        # Reproduce the old cap on the same carriers, before any Newton fallback.
        capped = solver.initialize_scalar_approximate_firth_with_active_samples(
            phenotype_vector=jnp.asarray(phenotype),
            genotype_vector=jnp.asarray(fixture.genotype_vector),
            offset_vector=jnp.asarray(offset),
            active_sample_mask=jnp.asarray(active),
            full_null_deviance=full_null_deviance,
            non_active_deviance=jnp.asarray(fixture.non_active_deviance),
            solver_parameters=parameters,
        )
        assert not bool(np.asarray(solver.run_initialized_scalar_pseudo_firth_solver(capped).valid_mask))
        assert bool(np.asarray(observed.valid_mask[variant_index]))
        for actual, expected in (
            (observed.beta[variant_index], reference.beta),
            (observed.standard_error[variant_index], reference.standard_error),
            (observed.chi_squared[variant_index], reference.chi_squared),
        ):
            tests.numerical.assert_absolute_difference_less_than(actual, expected, 5.0e-7)


@pytest.mark.parametrize("newton", [False, True])
def test_discarded_firth_updates_receive_no_inner_budget(monkeypatch: pytest.MonkeyPatch, *, newton: bool) -> None:
    """Preserve the fit but exclude stopped lanes from nested vmapped loops."""
    solver = regenie2_binary_firth_scalar_approx
    parameters = solver.build_scalar_approximate_firth_solver_parameters(build_binary_chunk_config())
    initial = solver.initialize_single_variant_regenie_approximate_firth(
        phenotype_vector=jnp.asarray([1.0, 1.0, 1.0, 0.0]),
        genotype_vector=jnp.ones((4,), dtype=jnp.float64),
        offset_vector=jnp.zeros((4,), dtype=jnp.float64),
        carrier_sample_mask=jnp.ones((4,), dtype=jnp.bool_),
        full_null_deviance=jnp.asarray(8.0 * math.log(2.0)),
        sparse_correction=jnp.asarray(0, dtype=jnp.bool_),
        solver_parameters=parameters,
    )
    batch = jax.tree.map(lambda value: jnp.stack([value] * 4), initial)
    # Use distinct inner limits to identify lanes without relying on callback order.
    inner_limits = jnp.asarray([3, 4, 5, 6], dtype=jnp.int32)
    outer_limits = jnp.asarray([3, 1, 3, 3], dtype=jnp.int32)
    batch = dataclasses.replace(
        batch,
        components=dataclasses.replace(batch.components, valid=jnp.asarray([False, True, True, True])),
        solver_parameters=dataclasses.replace(
            batch.solver_parameters,
            tolerance=jnp.asarray([1e-5, 1e-5, 1.0, 1e-5]),
            pseudo_maximum_iterations=outer_limits,
            newton_raphson_maximum_iterations=outer_limits,
            pseudo_inner_maximum_iterations=inner_limits,
            line_search_maximum_attempts=inner_limits,
        ),
    )
    # Budget masking applies to the nested JAX loops. Exercise them directly
    # so a CUDA-enabled parameter does not dispatch a native solver on CPU.
    iterate = solver.run_newton_firth_iterations if newton else solver.run_pseudo_firth_iterations

    def fit_lane(
        lane: regenie2_binary_firth_types.ScalarApproximateFirthInitialState,
    ) -> regenie2_binary_firth_types.ScalarFirthTerminalResult:
        return solver.finish_firth_iterations(lane, iterate(lane))

    reference = jax.jit(jax.vmap(fit_lane))(batch)
    budgets: list[int] = []

    def record_budget(limit: jax.Array) -> None:
        budgets.append(int(limit))

    fit_logistic = solver.fit_scalar_pseudo_logistic_step
    search = solver.run_scalar_line_search_with_minimum_variance

    def record_logistic(**operands: jax.Array) -> regenie2_binary_firth_types.ScalarPseudoLogisticState:
        jax.debug.callback(record_budget, operands["maximum_iterations"])
        return fit_logistic(**operands)

    def record_search(
        *, use_cuda_components: bool, **operands: jax.Array
    ) -> regenie2_binary_firth_types.ScalarLineSearchState:
        jax.debug.callback(record_budget, operands["maximum_attempts"])
        return search(use_cuda_components=use_cuda_components, **operands)

    # Exercise the CUDA control policy on CPU using the same JAX reduction for both runs.
    monkeypatch.setattr(
        regenie2_binary_firth_cuda_components,
        "compute_scalar_firth_components",
        functools.partial(solver.compute_scalar_firth_components_with_minimum_variance, use_cuda_components=False),
    )
    monkeypatch.setattr(solver, "fit_scalar_pseudo_logistic_step", record_logistic)
    monkeypatch.setattr(solver, "run_scalar_line_search_with_minimum_variance", record_search)
    observed = jax.jit(jax.vmap(fit_lane))(
        dataclasses.replace(
            batch, solver_parameters=dataclasses.replace(batch.solver_parameters, use_cuda_components=True)
        )
    )
    jax.effects_barrier()

    # Invalid, capped after one update, converged at the second check, still active.
    assert sorted(limit for limit in budgets if limit) == [4, 5, 6, 6, 6]
    np.testing.assert_array_equal(observed.valid_mask, [False, False, True, False])
    for field in dataclasses.fields(reference):
        np.testing.assert_array_equal(getattr(observed, field.name), getattr(reference, field.name))


def test_scalar_line_search_with_zero_attempts_retains_trusted_state() -> None:
    """Do not move beta when the line-search budget is exhausted up front."""
    fixture = build_scalar_firth_fixture()
    current_components = compute_fixture_components(fixture)
    observed = regenie2_binary_firth_scalar_approx.run_scalar_line_search_with_minimum_variance(
        phenotype_vector=jnp.asarray(fixture.phenotype_vector),
        genotype_vector=jnp.asarray(fixture.genotype_vector),
        offset_vector=jnp.asarray(fixture.offset_vector),
        active_sample_mask=jnp.asarray(fixture.active_sample_mask),
        non_active_deviance=jnp.asarray(fixture.non_active_deviance),
        current_beta=jnp.asarray(fixture.beta),
        current_penalized_deviance=current_components.penalized_deviance,
        current_genotype_information=current_components.genotype_information,
        current_score=current_components.score,
        current_valid=current_components.valid,
        initial_step_size=jnp.asarray(1.0),
        maximum_attempts=0,
        minimum_variance=jnp.asarray(1.0e-10),
        use_cuda_components=False,
    )

    tests.numerical.assert_absolute_difference_less_than(observed.beta, fixture.beta, 1.0e-15)
    tests.numerical.assert_absolute_difference_less_than(
        observed.penalized_deviance,
        current_components.penalized_deviance,
        1.0e-15,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.genotype_information,
        current_components.genotype_information,
        1.0e-15,
    )
    tests.numerical.assert_absolute_difference_less_than(observed.score, current_components.score, 1.0e-15)
    assert int(np.asarray(observed.attempt_count)) == 0
    assert not bool(np.asarray(observed.accepted))
    assert bool(np.asarray(observed.valid))


def test_sparse_initialization_accounts_for_inactive_null_deviance() -> None:
    """Retain the full-sample null objective while solving on carriers only."""
    phenotype = jnp.asarray([0.0, 1.0, 0.0, 1.0, 1.0], dtype=jnp.float64)
    genotype = jnp.asarray([0.0, 1.0, 0.0, 1.5, 0.0], dtype=jnp.float64)
    offset = jnp.asarray([-0.2, 0.1, 0.0, 0.3, -0.1], dtype=jnp.float64)
    carrier_mask = genotype > 0.5
    null_probability = regenie2_binary_logistic.compute_regenie_logistic_probability(offset)
    full_null_deviance = regenie2_binary_logistic.compute_logistic_deviance(
        phenotype,
        null_probability,
        jnp.ones_like(phenotype, dtype=jnp.bool_),
    )
    solver_parameters = regenie2_binary_firth_scalar_approx.build_scalar_approximate_firth_solver_parameters(
        build_binary_chunk_config()
    )

    observed = regenie2_binary_firth_scalar_approx.initialize_single_variant_regenie_approximate_firth(
        phenotype_vector=phenotype,
        genotype_vector=genotype,
        offset_vector=offset,
        carrier_sample_mask=carrier_mask,
        full_null_deviance=full_null_deviance,
        sparse_correction=jnp.asarray(1, dtype=jnp.bool_),
        solver_parameters=solver_parameters,
    )
    active_null_deviance = regenie2_binary_logistic.compute_logistic_deviance(
        phenotype,
        null_probability,
        carrier_mask,
    )

    np.testing.assert_array_equal(np.asarray(observed.active_sample_mask), np.asarray(carrier_mask))
    tests.numerical.assert_absolute_difference_less_than(
        observed.non_active_deviance,
        np.asarray(full_null_deviance - active_null_deviance),
        1.0e-12,
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.deviance_null,
        np.asarray(full_null_deviance - jnp.log(observed.components.genotype_information)),
        1.0e-12,
    )


def test_scalar_newton_solver_converges_on_regular_dense_lane() -> None:
    """Reach a valid finite terminal result from a shared initialization."""
    phenotype = jnp.asarray([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float64)
    genotype = jnp.asarray([0.1, 1.2, 0.4, 1.8, 1.1, 0.3, 1.6, 0.7], dtype=jnp.float64)
    offset = jnp.asarray([-0.1, 0.1, -0.05, 0.2, 0.1, -0.1, 0.15, 0.0], dtype=jnp.float64)
    null_probability = regenie2_binary_logistic.compute_regenie_logistic_probability(offset)
    full_null_deviance = regenie2_binary_logistic.compute_logistic_deviance(
        phenotype,
        null_probability,
        jnp.ones_like(phenotype, dtype=jnp.bool_),
    )
    solver_parameters = regenie2_binary_firth_scalar_approx.build_scalar_approximate_firth_solver_parameters(
        build_binary_chunk_config()
    )
    initial_state = regenie2_binary_firth_scalar_approx.initialize_single_variant_regenie_approximate_firth(
        phenotype_vector=phenotype,
        genotype_vector=genotype,
        offset_vector=offset,
        carrier_sample_mask=jnp.ones_like(phenotype, dtype=jnp.bool_),
        full_null_deviance=full_null_deviance,
        sparse_correction=jnp.asarray(0, dtype=jnp.bool_),
        solver_parameters=solver_parameters,
    )

    terminal = regenie2_binary_firth_scalar_approx.run_initialized_scalar_newton_raphson_firth_solver(initial_state)
    terminal_components = regenie2_binary_firth_scalar_approx.compute_scalar_firth_components_with_minimum_variance(
        phenotype_vector=phenotype,
        genotype_vector=genotype,
        offset_vector=offset,
        active_sample_mask=jnp.ones_like(phenotype, dtype=jnp.bool_),
        non_active_deviance=jnp.asarray(0.0),
        beta=terminal.beta,
        minimum_variance=solver_parameters.minimum_variance,
        use_cuda_components=False,
    )

    assert bool(np.asarray(terminal.valid_mask))
    assert float(np.abs(np.asarray(terminal_components.score))) < 1.0e-8
    assert float(np.asarray(terminal.chi_squared)) >= 0.0
    assert float(np.asarray(terminal.standard_error)) > 0.0


@pytest.mark.parametrize("maximum_iterations", [30, 60])
@pytest.mark.parametrize("use_cuda_components", [False, True])
@pytest.mark.parametrize("compact", [False, True], ids=["dense", "padded-compact"])
def test_mixed_scalar_batch_preserves_independent_solver_results(
    maximum_iterations: int,
    *,
    compact: bool,
    use_cuda_components: bool,
) -> None:
    """Retain pseudo and Newton results beside padded and failed-null lanes."""
    if use_cuda_components and os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_FIRTH") != "1":
        pytest.skip("Native CUDA cases require an initialized Firth FFI target in this process.")
    kernel_config = build_binary_chunk_config()
    kernel_config = dataclasses.replace(
        kernel_config,
        approximate_firth=dataclasses.replace(
            kernel_config.approximate_firth,
            maximum_iterations=maximum_iterations,
            use_cuda_components=use_cuda_components,
        ),
    )
    parameters = regenie2_binary_firth_scalar_approx.build_scalar_approximate_firth_solver_parameters(kernel_config)

    def initialize_lane(
        phenotype: jax.Array,
        genotype: jax.Array,
        offset: jax.Array,
    ) -> regenie2_binary_firth_types.ScalarApproximateFirthInitialState:
        active_sample_mask = jnp.ones_like(phenotype, dtype=jnp.bool_)
        full_null_deviance = regenie2_binary_logistic.compute_logistic_deviance(
            phenotype,
            regenie2_binary_logistic.compute_regenie_logistic_probability(offset),
            active_sample_mask,
        )
        if compact:
            padding = (0, regenie2_binary_firth_cuda_components.COMPACT_PSEUDO_SAMPLE_COUNT - phenotype.size)
            return regenie2_binary_firth_scalar_approx.initialize_compact_carrier_regenie_approximate_firth(
                phenotype_vector=jnp.pad(phenotype, padding),
                genotype_vector=jnp.pad(genotype, padding),
                offset_vector=jnp.pad(offset, padding),
                active_carrier_slot_mask=jnp.pad(active_sample_mask, padding),
                full_null_deviance=full_null_deviance,
                solver_parameters=parameters,
            )
        return regenie2_binary_firth_scalar_approx.initialize_single_variant_regenie_approximate_firth(
            phenotype_vector=phenotype,
            genotype_vector=genotype,
            offset_vector=offset,
            carrier_sample_mask=active_sample_mask,
            full_null_deviance=full_null_deviance,
            sparse_correction=jnp.asarray(0, dtype=jnp.bool_),
            solver_parameters=parameters,
        )

    pseudo_initial_state = initialize_lane(
        jnp.asarray([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        jnp.asarray([0.25, 0.25, 0.75, 0.75, 1.0, 1.0, 1.25, 1.25], dtype=jnp.float32),
        jnp.zeros((8,), dtype=jnp.float64),
    )
    # Five cases among seven carriers give the nonzero Firth optimum log(11 / 5).
    # Hard calls avoid a decimal fixture that stalls just above tolerance in
    # the unchanged CUDA scalar solver when step-halving reaches roundoff.
    newton_initial_state = initialize_lane(
        jnp.asarray([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        jnp.asarray([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float32),
        jnp.zeros((8,), dtype=jnp.float64),
    )
    newton_initial_state = dataclasses.replace(
        newton_initial_state,
        solver_parameters=dataclasses.replace(
            newton_initial_state.solver_parameters, pseudo_maximum_iterations=jnp.asarray(0, dtype=jnp.int32)
        ),
    )
    failed_null_initial_state = dataclasses.replace(
        newton_initial_state,
        deviance_null=jnp.asarray(jnp.nan),
    )
    pseudo_reference = regenie2_binary_firth_scalar_approx.run_initialized_scalar_pseudo_firth_solver(
        pseudo_initial_state
    )
    rejected_pseudo = regenie2_binary_firth_scalar_approx.run_initialized_scalar_pseudo_firth_solver(
        newton_initial_state
    )
    newton_reference = regenie2_binary_firth_scalar_approx.run_initialized_scalar_newton_raphson_firth_solver(
        newton_initial_state
    )
    assert bool(np.asarray(pseudo_reference.valid_mask))
    assert not bool(np.asarray(rejected_pseudo.valid_mask))
    assert bool(np.asarray(newton_reference.valid_mask))
    initial_states = jax.tree.map(
        lambda *values: jnp.stack(values),
        pseudo_initial_state,
        newton_initial_state,
        newton_initial_state,
        failed_null_initial_state,
    )
    solve_batch = jax.jit(regenie2_binary_firth_batch_compute.resolve_initialized_scalar_firth_batch)
    reference = regenie2_binary_firth_scalar_approx.finalize_scalar_firth_terminal_result(
        jax.tree.map(lambda *values: jnp.stack(values), pseudo_reference, newton_reference)
    )
    # Exercise the same executable with a Newton lane, only a pseudo success,
    # and no active lanes. Masked Newton outputs must never replace a valid fit.
    for active_count in (2, 1, 0):
        active_mask = np.arange(4) < active_count
        observed = solve_batch(initial_states=initial_states, solver_active_mask=jnp.asarray(active_mask))
        np.testing.assert_array_equal(observed.valid_mask, active_mask)
        for field_name in ("beta", "standard_error", "chi_squared", "log10_p_value"):
            observed_values = np.asarray(getattr(observed, field_name))
            tests.numerical.assert_absolute_difference_less_than(
                observed_values[:active_count],
                np.asarray(getattr(reference, field_name))[:active_count],
                1.0e-10,
            )
            assert bool(np.all(np.isnan(observed_values[active_count:])))


def test_finalization_uses_chi_square_tail_without_changing_status() -> None:
    """Convert the terminal likelihood ratio and retain exact validity."""
    terminal = regenie2_binary_firth_types.ScalarFirthTerminalResult(
        beta=jnp.asarray([0.5, -0.2], dtype=jnp.float64),
        standard_error=jnp.asarray([0.2, 0.3], dtype=jnp.float64),
        chi_squared=jnp.asarray([4.0, 0.0], dtype=jnp.float64),
        valid_mask=jnp.asarray([True, False]),
    )
    observed = regenie2_binary_firth_scalar_approx.finalize_scalar_firth_terminal_result(terminal)
    reference_log10_p_value = np.asarray(
        [-math.log10(math.erfc(math.sqrt(2.0))), 0.0],
        dtype=np.float64,
    )

    tests.numerical.assert_absolute_difference_less_than(observed.log10_p_value, reference_log10_p_value, 1.0e-12)
    np.testing.assert_array_equal(np.asarray(observed.valid_mask), np.asarray([True, False]))


@pytest.mark.parametrize("sample_count", [63, 64, 65, 128, 129, 2504, 16384, 16385])
@pytest.mark.parametrize("use_cuda_components", [False, True])
def test_cuda_pseudo_dispatch_respects_static_capability_and_width(
    sample_count: int, *, use_cuda_components: bool
) -> None:
    """Trace the actual outer solver without executing a GPU custom call on the CPU test host."""
    solver = regenie2_binary_firth_scalar_approx
    parameters = solver.build_scalar_approximate_firth_solver_parameters(build_binary_chunk_config())
    initial = solver.initialize_compact_carrier_regenie_approximate_firth(
        phenotype_vector=jnp.arange(sample_count) % 2,
        genotype_vector=jnp.ones(sample_count),
        offset_vector=jnp.zeros(sample_count),
        active_carrier_slot_mask=jnp.ones(sample_count, dtype=jnp.bool_),
        full_null_deviance=jnp.asarray(2.0 * sample_count * math.log(2.0)),
        solver_parameters=parameters,
    )
    initial = dataclasses.replace(
        initial,
        solver_parameters=dataclasses.replace(parameters, use_cuda_components=use_cuda_components),
    )
    lowered = jax.jit(solver.run_initialized_scalar_pseudo_firth_solver).lower(initial).as_text()
    targets = regenie2_binary_firth_cuda_components
    native_solver = use_cuda_components and (sample_count == 64 or 129 <= sample_count <= 16384)
    assert (targets.FIRTH_COMPONENTS_FFI_TARGET in lowered) == (use_cuda_components and not native_solver)
    assert (targets.FIRTH_SOLVER_FFI_TARGET in lowered) == native_solver

    if sample_count == 64 and use_cuda_components:
        # The dense 64-sample cohort has a constant step limit even though
        # its shape is the same as a padded, dynamically configured carrier row.
        solve_newton = jax.jit(solver.run_initialized_scalar_newton_raphson_firth_solver)
        assert targets.FIRTH_SOLVER_FFI_TARGET not in solve_newton.lower(initial).as_text()
        carriers = dataclasses.replace(
            initial, solver_parameters=dataclasses.replace(initial.solver_parameters, compact_carriers=True)
        )
        assert targets.FIRTH_SOLVER_FFI_TARGET in solve_newton.lower(carriers).as_text()
