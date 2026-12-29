"""Fixed-batch Firth computation helpers."""

from __future__ import annotations

import dataclasses
import functools
import typing
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from g.compute.regenie2_binary import candidates as regenie2_binary_candidate_planning
from g.compute.regenie2_binary.firth import scalar_approx as regenie2_binary_firth_scalar_approx
from g.compute.regenie2_binary.firth import types as regenie2_binary_firth_types

if typing.TYPE_CHECKING:
    import collections.abc

    from g.compute.regenie2_binary import config as regenie2_binary_config


SPARSE_FIRTH_CARRIER_CAPACITY = 64


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FirthLaneStreamPlan:
    """Fixed-shape lane stream selected from a candidate batch."""

    lane_indices: jax.Array
    active_mask: jax.Array
    active_count: jax.Array


def resolve_initialized_scalar_firth_batch(
    *,
    initial_states: regenie2_binary_firth_types.ScalarApproximateFirthInitialState,
    solver_active_mask: jax.Array,
) -> regenie2_binary_firth_types.FirthVariantResult:
    """Run pseudo-Firth and select Newton results only for failed active lanes."""
    active_initial_states = initial_states
    # A vmapped loop continues until every lane stops. Excluding unused CUDA
    # lanes shortens those phases; the CPU path avoids the extra masking work.
    if initial_states.solver_parameters.use_cuda_components:
        active_initial_states = dataclasses.replace(
            initial_states,
            components=dataclasses.replace(
                initial_states.components,
                valid=initial_states.components.valid & solver_active_mask,
            ),
        )
    pseudo_terminal_result = jax.vmap(regenie2_binary_firth_scalar_approx.run_initialized_scalar_pseudo_firth_solver)(
        active_initial_states
    )
    fallback_mask = solver_active_mask & (~pseudo_terminal_result.valid_mask)

    def run_newton_raphson_fallback(
        states: regenie2_binary_firth_types.ScalarApproximateFirthInitialState,
    ) -> regenie2_binary_firth_types.ScalarFirthTerminalResult:
        fallback_initial_states = states
        if states.solver_parameters.use_cuda_components:
            fallback_initial_states = dataclasses.replace(
                states,
                components=dataclasses.replace(
                    states.components,
                    valid=states.components.valid & fallback_mask,
                ),
            )
        newton_raphson_terminal_result = jax.vmap(
            regenie2_binary_firth_scalar_approx.run_initialized_scalar_newton_raphson_firth_solver
        )(fallback_initial_states)
        return regenie2_binary_firth_types.ScalarFirthTerminalResult(
            beta=jnp.where(
                fallback_mask,
                newton_raphson_terminal_result.beta,
                pseudo_terminal_result.beta,
            ),
            standard_error=jnp.where(
                fallback_mask,
                newton_raphson_terminal_result.standard_error,
                pseudo_terminal_result.standard_error,
            ),
            chi_squared=jnp.where(
                fallback_mask,
                newton_raphson_terminal_result.chi_squared,
                pseudo_terminal_result.chi_squared,
            ),
            valid_mask=jnp.where(
                fallback_mask,
                newton_raphson_terminal_result.valid_mask,
                pseudo_terminal_result.valid_mask,
            ),
        )

    # The native solver skips invalid lanes before its first iteration. A
    # host predicate would synchronize the stream even for an empty mask.
    if regenie2_binary_firth_scalar_approx.uses_cuda_newton_solver(initial_states):
        terminal_result = run_newton_raphson_fallback(initial_states)
    else:
        terminal_result = jax.lax.cond(
            jnp.any(fallback_mask),
            run_newton_raphson_fallback,
            lambda _: pseudo_terminal_result,
            initial_states,
        )
    active_result = regenie2_binary_firth_scalar_approx.finalize_scalar_firth_terminal_result(terminal_result)
    empty_result = regenie2_binary_firth_types.build_empty_firth_variant_result(solver_active_mask.shape[0])
    return regenie2_binary_firth_types.FirthVariantResult(
        beta=jnp.where(solver_active_mask, active_result.beta, empty_result.beta),
        standard_error=jnp.where(
            solver_active_mask,
            active_result.standard_error,
            empty_result.standard_error,
        ),
        chi_squared=jnp.where(solver_active_mask, active_result.chi_squared, empty_result.chi_squared),
        log10_p_value=jnp.where(
            solver_active_mask,
            active_result.log10_p_value,
            empty_result.log10_p_value,
        ),
        valid_mask=jnp.where(solver_active_mask, active_result.valid_mask, empty_result.valid_mask),
    )


def compute_scalar_firth_multi_variantwise(
    null_firth_offset_matrix: jax.Array,
    phenotype_matrix: jax.Array,
    flat_trait_indices: jax.Array,
    genotype_matrix_by_variant: jax.Array,
    carrier_sample_mask: jax.Array,
    full_null_deviance: jax.Array,
    skip_firth_mask: jax.Array,
    sparse_correction_mask: jax.Array,
    null_failed_mask: jax.Array,
    kernel_config: regenie2_binary_config.BinaryChunkConfig,
) -> regenie2_binary_firth_types.FirthVariantResult:
    """Compute scalar Firth fits for lane-specific multi-trait candidates."""
    solver_parameters = regenie2_binary_firth_scalar_approx.build_scalar_approximate_firth_solver_parameters(
        kernel_config
    )

    def initialize_variant(
        trait_index: jax.Array,
        genotype_vector: jax.Array,
        lane_carrier_sample_mask: jax.Array,
        lane_full_null_deviance: jax.Array,
        sparse_correction: jax.Array,
    ) -> regenie2_binary_firth_types.ScalarApproximateFirthInitialState:
        return regenie2_binary_firth_scalar_approx.initialize_single_variant_regenie_approximate_firth(
            phenotype_vector=jnp.take(phenotype_matrix, trait_index, axis=0),
            genotype_vector=genotype_vector,
            offset_vector=jnp.take(null_firth_offset_matrix, trait_index, axis=0),
            carrier_sample_mask=lane_carrier_sample_mask,
            full_null_deviance=lane_full_null_deviance,
            sparse_correction=sparse_correction,
            solver_parameters=solver_parameters,
        )

    initial_states = jax.vmap(initialize_variant)(
        flat_trait_indices,
        genotype_matrix_by_variant,
        carrier_sample_mask,
        full_null_deviance,
        sparse_correction_mask,
    )
    return resolve_initialized_scalar_firth_batch(
        initial_states=initial_states,
        solver_active_mask=(~skip_firth_mask) & (~null_failed_mask),
    )


def build_compact_sparse_carrier_indices(*, carrier_sample_mask: jax.Array) -> jax.Array:
    """Build fixed-capacity carrier sample indices for sparse Firth lanes."""
    sample_count = carrier_sample_mask.shape[1]
    if sample_count > regenie2_binary_candidate_planning.JAX_INT32_INDEX_MAXIMUM:
        message = "Sparse Firth sample count exceeds the JAX int32 index domain."
        raise ValueError(message)
    return jax.vmap(
        lambda carrier_mask: regenie2_binary_candidate_planning.build_compact_int32_indices(
            carrier_mask,
            SPARSE_FIRTH_CARRIER_CAPACITY,
        )
    )(carrier_sample_mask)


def build_firth_lane_stream_plan(
    active_lane_mask: jax.Array,
    lane_positions: jax.Array,
    active_count: jax.Array,
    stream_capacity: int,
) -> FirthLaneStreamPlan:
    """Pack lanes in ascending order using their rank in the selected stream."""
    lane_count = active_lane_mask.shape[0]
    if lane_count > regenie2_binary_candidate_planning.JAX_INT32_INDEX_MAXIMUM:
        message = "Firth lane stream exceeds the JAX int32 index domain."
        raise ValueError(message)
    source_indices = jnp.arange(lane_count, dtype=jnp.int32)
    destinations = jnp.where(active_lane_mask, lane_positions, jnp.int32(stream_capacity))
    lane_indices = jnp.zeros(stream_capacity, dtype=jnp.int32).at[destinations].set(source_indices, mode="drop")
    return FirthLaneStreamPlan(
        lane_indices=lane_indices,
        active_mask=jnp.arange(stream_capacity, dtype=jnp.int32) < active_count,
        active_count=active_count,
    )


def compute_nonempty_firth_batches(
    *,
    compute_active_batch: collections.abc.Callable[[jax.Array], regenie2_binary_firth_types.FirthVariantResult],
    batch_count: int,
    active_count: jax.Array,
    batch_size: int,
) -> regenie2_binary_firth_types.FirthVariantResult:
    """Run one lane stream whose caller already checked that it contains candidates."""
    empty = regenie2_binary_firth_types.build_empty_firth_variant_result(batch_size)

    def compute_if_active(batch_index: jax.Array) -> regenie2_binary_firth_types.FirthVariantResult:
        return jax.lax.cond(batch_index * batch_size < active_count, compute_active_batch, lambda _: empty, batch_index)

    # Keep the common one- and two-batch paths free of a redundant control
    # transfer for the first batch. Bound code size for larger plans.
    if batch_count <= 2:
        first = compute_active_batch(jnp.int32(0))
        if batch_count == 1:
            return first
        second = compute_if_active(jnp.int32(1))
        return jax.tree.map(lambda left, right: jnp.concatenate((left, right)), first, second)

    batches = jax.lax.map(compute_if_active, jnp.arange(batch_count, dtype=jnp.int32))
    return regenie2_binary_firth_types.flatten_batched_firth_variant_result(batches)


def compute_compact_sparse_firth_variantwise_fixed_batches_with_solver_parameters(
    *,
    phenotype_matrix: jax.Array,
    genotype_matrix_by_variant: jax.Array,
    offset_matrix: jax.Array,
    active_carrier_slot_mask: jax.Array,
    full_null_deviance: jax.Array,
    active_mask: jax.Array,
    fallback_count: jax.Array,
    firth_batch_size: int,
    null_failed_mask: jax.Array,
    solver_parameters: regenie2_binary_firth_types.ScalarApproximateFirthSolverParameters,
) -> regenie2_binary_firth_types.FirthVariantResult:
    """Compute compact sparse fixed batches with explicit solver policy."""
    batch_count = active_mask.shape[0] // firth_batch_size
    phenotype_batches = phenotype_matrix.reshape((batch_count, firth_batch_size, -1))
    genotype_batches = genotype_matrix_by_variant.reshape((batch_count, firth_batch_size, -1))
    offset_batches = offset_matrix.reshape((batch_count, firth_batch_size, -1))
    active_carrier_slot_mask_batches = active_carrier_slot_mask.reshape((batch_count, firth_batch_size, -1))
    active_mask_batches = active_mask.reshape((batch_count, firth_batch_size))
    full_null_deviance_batches = full_null_deviance.reshape((batch_count, firth_batch_size))
    null_failed_mask_batches = null_failed_mask.reshape((batch_count, firth_batch_size))

    def initialize_compact_lane(
        phenotype_vector: jax.Array,
        genotype_vector: jax.Array,
        offset_vector: jax.Array,
        carrier_slot_mask: jax.Array,
        lane_full_null_deviance: jax.Array,
    ) -> regenie2_binary_firth_types.ScalarApproximateFirthInitialState:
        return regenie2_binary_firth_scalar_approx.initialize_compact_carrier_regenie_approximate_firth(
            phenotype_vector=phenotype_vector,
            genotype_vector=genotype_vector,
            offset_vector=offset_vector,
            active_carrier_slot_mask=carrier_slot_mask,
            full_null_deviance=lane_full_null_deviance,
            solver_parameters=solver_parameters,
        )

    initialize_compact_batch = jax.vmap(initialize_compact_lane)

    def compute_active_batch(batch_index: jax.Array) -> regenie2_binary_firth_types.FirthVariantResult:
        initial_states = initialize_compact_batch(
            phenotype_batches[batch_index],
            genotype_batches[batch_index],
            offset_batches[batch_index],
            active_carrier_slot_mask_batches[batch_index],
            full_null_deviance_batches[batch_index],
        )
        return resolve_initialized_scalar_firth_batch(
            initial_states=initial_states,
            solver_active_mask=active_mask_batches[batch_index] & (~null_failed_mask_batches[batch_index]),
        )

    return compute_nonempty_firth_batches(
        compute_active_batch=compute_active_batch,
        batch_count=batch_count,
        active_count=fallback_count,
        batch_size=firth_batch_size,
    )


@functools.partial(
    jax.jit,
    static_argnames=("firth_batch_size", "kernel_config"),
)
def compute_scalar_firth_multi_variantwise_fixed_batches_without_sparse_compaction(
    *,
    null_firth_offset_matrix: jax.Array,
    phenotype_matrix: jax.Array,
    flat_trait_indices: jax.Array,
    genotype_matrix_by_variant: jax.Array,
    carrier_sample_mask: jax.Array,
    full_null_deviance: jax.Array,
    active_mask: jax.Array,
    sparse_correction_mask: jax.Array,
    fallback_count: jax.Array,
    firth_batch_size: int,
    null_failed_mask: jax.Array,
    kernel_config: regenie2_binary_config.BinaryChunkConfig,
) -> regenie2_binary_firth_types.FirthVariantResult:
    """Compute scalar Firth fits for flattened candidate lanes using fixed-size batches."""
    batch_count = active_mask.shape[0] // firth_batch_size
    trait_index_batches = flat_trait_indices.reshape((batch_count, firth_batch_size))
    genotype_batches = genotype_matrix_by_variant.reshape((batch_count, firth_batch_size, -1))
    carrier_sample_mask_batches = carrier_sample_mask.reshape((batch_count, firth_batch_size, -1))
    full_null_deviance_batches = full_null_deviance.reshape((batch_count, firth_batch_size))
    active_mask_batches = active_mask.reshape((batch_count, firth_batch_size))
    sparse_correction_mask_batches = sparse_correction_mask.reshape((batch_count, firth_batch_size))
    null_failed_mask_batches = null_failed_mask.reshape((batch_count, firth_batch_size))

    def compute_active_batch(batch_index: jax.Array) -> regenie2_binary_firth_types.FirthVariantResult:
        return compute_scalar_firth_multi_variantwise(
            null_firth_offset_matrix=null_firth_offset_matrix,
            phenotype_matrix=phenotype_matrix,
            flat_trait_indices=trait_index_batches[batch_index],
            genotype_matrix_by_variant=genotype_batches[batch_index],
            carrier_sample_mask=carrier_sample_mask_batches[batch_index],
            full_null_deviance=full_null_deviance_batches[batch_index],
            skip_firth_mask=~active_mask_batches[batch_index],
            sparse_correction_mask=sparse_correction_mask_batches[batch_index],
            null_failed_mask=null_failed_mask_batches[batch_index],
            kernel_config=kernel_config,
        )

    return compute_nonempty_firth_batches(
        compute_active_batch=compute_active_batch,
        batch_count=batch_count,
        active_count=fallback_count,
        batch_size=firth_batch_size,
    )


def compute_scalar_firth_multi_variantwise_fixed_batches(
    *,
    candidate_inputs: regenie2_binary_candidate_planning.ScalarFirthCandidateBatchInputs,
    fallback_count: jax.Array,
    firth_batch_size: int,
    kernel_config: regenie2_binary_config.BinaryChunkConfig,
) -> regenie2_binary_firth_types.FirthVariantResult:
    """Compute scalar Firth fits with compact sparse lanes when eligible."""
    active_mask = candidate_inputs.lanes.flat_active_mask
    empty_result = regenie2_binary_firth_types.build_empty_firth_variant_result(active_mask.shape[0])

    def compute_without_sparse_compaction(_: None) -> regenie2_binary_firth_types.FirthVariantResult:
        return compute_scalar_firth_multi_variantwise_fixed_batches_without_sparse_compaction(
            null_firth_offset_matrix=candidate_inputs.null_firth_offset_matrix,
            phenotype_matrix=candidate_inputs.lanes.phenotype_matrix,
            flat_trait_indices=candidate_inputs.lanes.flat_trait_indices,
            genotype_matrix_by_variant=candidate_inputs.genotype_matrix_by_variant,
            carrier_sample_mask=candidate_inputs.carrier_sample_mask,
            full_null_deviance=candidate_inputs.full_null_deviance,
            active_mask=active_mask,
            sparse_correction_mask=candidate_inputs.sparse_correction_mask,
            fallback_count=fallback_count,
            firth_batch_size=firth_batch_size,
            null_failed_mask=candidate_inputs.null_failed_mask,
            kernel_config=kernel_config,
        )

    carrier_count = jnp.sum(candidate_inputs.carrier_sample_mask, axis=1, dtype=jnp.int32)
    compact_sparse_lane_mask = (
        active_mask & candidate_inputs.sparse_correction_mask & (carrier_count <= SPARSE_FIRTH_CARRIER_CAPACITY)
    )

    compact_prefix = jnp.cumsum(compact_sparse_lane_mask, dtype=jnp.int32)
    compact_count = compact_prefix[-1]
    dense_count = jnp.sum(active_mask, dtype=jnp.int32) - compact_count

    def compute_split_path(*, paired: bool) -> regenie2_binary_firth_types.FirthVariantResult:
        # Each active index is its dense rank plus the number of compact
        # lanes preceding it, or its compact rank. Both ranks start at zero.
        stream_capacity = firth_batch_size if paired else active_mask.shape[0]
        dense_lane_mask = active_mask & (~compact_sparse_lane_mask)
        dense_positions = jnp.arange(active_mask.shape[0], dtype=jnp.int32) - compact_prefix
        compact_positions = compact_prefix - jnp.int32(1)
        dense_stream_plan = build_firth_lane_stream_plan(dense_lane_mask, dense_positions, dense_count, stream_capacity)
        compact_stream_plan = build_firth_lane_stream_plan(
            compact_sparse_lane_mask, compact_positions, compact_count, stream_capacity
        )

        def compute_dense_stream(_: None) -> regenie2_binary_firth_types.FirthVariantResult:
            return compute_scalar_firth_multi_variantwise_fixed_batches_without_sparse_compaction(
                null_firth_offset_matrix=candidate_inputs.null_firth_offset_matrix,
                phenotype_matrix=candidate_inputs.lanes.phenotype_matrix,
                flat_trait_indices=jnp.take(
                    candidate_inputs.lanes.flat_trait_indices,
                    dense_stream_plan.lane_indices,
                    axis=0,
                ),
                genotype_matrix_by_variant=jnp.take(
                    candidate_inputs.genotype_matrix_by_variant,
                    dense_stream_plan.lane_indices,
                    axis=0,
                ),
                carrier_sample_mask=jnp.take(
                    candidate_inputs.carrier_sample_mask,
                    dense_stream_plan.lane_indices,
                    axis=0,
                ),
                full_null_deviance=jnp.take(
                    candidate_inputs.full_null_deviance,
                    dense_stream_plan.lane_indices,
                    axis=0,
                ),
                active_mask=dense_stream_plan.active_mask,
                # A static dense mask lets XLA remove the inactive-sample
                # null deviance reduction. Preserve masked fits on overflow.
                sparse_correction_mask=(
                    jnp.zeros_like(dense_stream_plan.active_mask)
                    if paired
                    else jnp.take(candidate_inputs.sparse_correction_mask, dense_stream_plan.lane_indices, axis=0)
                ),
                fallback_count=dense_stream_plan.active_count,
                firth_batch_size=firth_batch_size,
                null_failed_mask=jnp.take(
                    candidate_inputs.null_failed_mask,
                    dense_stream_plan.lane_indices,
                    axis=0,
                ),
                kernel_config=kernel_config,
            )

        if paired:
            dense_result = compute_dense_stream(None)
        else:
            dense_result = jax.lax.cond(
                dense_stream_plan.active_count > 0,
                compute_dense_stream,
                lambda _: empty_result,
                operand=None,
            )

        # The split path is entered only when at least one compact lane is active.
        compact_carrier_sample_mask = jnp.take(
            candidate_inputs.carrier_sample_mask,
            compact_stream_plan.lane_indices,
            axis=0,
        )
        compact_carrier_indices = build_compact_sparse_carrier_indices(
            carrier_sample_mask=compact_carrier_sample_mask,
        )
        compact_carrier_count = jnp.take(carrier_count, compact_stream_plan.lane_indices, axis=0)
        compact_carrier_slot_mask = (
            jnp.arange(SPARSE_FIRTH_CARRIER_CAPACITY, dtype=jnp.int32)[None, :] < compact_carrier_count[:, None]
        ) & compact_stream_plan.active_mask[:, None]
        compact_lane_indices = compact_stream_plan.lane_indices[:, None]
        compact_trait_indices = jnp.take(
            candidate_inputs.lanes.flat_trait_indices,
            compact_stream_plan.lane_indices,
            axis=0,
        )[:, None]
        compact_genotype_matrix = candidate_inputs.genotype_matrix_by_variant[
            compact_lane_indices,
            compact_carrier_indices,
        ]
        compact_phenotype_matrix = candidate_inputs.lanes.phenotype_matrix[
            compact_trait_indices,
            compact_carrier_indices,
        ]
        compact_offset_matrix = candidate_inputs.null_firth_offset_matrix[
            compact_trait_indices,
            compact_carrier_indices,
        ]
        compact_result = compute_compact_sparse_firth_variantwise_fixed_batches_with_solver_parameters(
            phenotype_matrix=jnp.asarray(compact_phenotype_matrix, dtype=jnp.float64),
            genotype_matrix_by_variant=jnp.asarray(compact_genotype_matrix, dtype=jnp.float64),
            offset_matrix=jnp.asarray(compact_offset_matrix, dtype=jnp.float64),
            active_carrier_slot_mask=compact_carrier_slot_mask,
            full_null_deviance=jnp.take(
                candidate_inputs.full_null_deviance,
                compact_stream_plan.lane_indices,
                axis=0,
            ),
            active_mask=compact_stream_plan.active_mask,
            fallback_count=compact_stream_plan.active_count,
            firth_batch_size=firth_batch_size,
            null_failed_mask=jnp.take(
                candidate_inputs.null_failed_mask,
                compact_stream_plan.lane_indices,
                axis=0,
            ),
            solver_parameters=regenie2_binary_firth_scalar_approx.build_scalar_approximate_firth_solver_parameters(
                kernel_config
            ),
        )
        dense_lookup = jnp.where(dense_lane_mask, dense_positions, jnp.int32(0))
        compact_lookup = jnp.where(compact_sparse_lane_mask, compact_positions, jnp.int32(0))

        def restore_order(dense: jax.Array, compact: jax.Array, empty: jax.Array) -> jax.Array:
            selected = jnp.where(compact_sparse_lane_mask, compact[compact_lookup], dense[dense_lookup])
            return jnp.where(active_mask, selected, empty)

        return jax.tree.map(restore_order, dense_result, compact_result, empty_result)

    def compute_unsplit_path(_: None) -> regenie2_binary_firth_types.FirthVariantResult:
        return jax.lax.cond(fallback_count > 0, compute_without_sparse_compaction, lambda _: empty_result, None)

    if kernel_config.approximate_firth.use_cuda_components and active_mask.shape[0] == 2 * firth_batch_size:
        # A common two-batch plan contains one nonempty batch of each kind.
        # A sparse correction above the carrier limit needs a masked
        # full-width fit. Keep it on the general path in the same dispatch.
        masked_dense = active_mask & candidate_inputs.sparse_correction_mask & ~compact_sparse_lane_mask
        paired = (
            (jnp.minimum(compact_count, dense_count) > 0)
            & (jnp.maximum(compact_count, dense_count) <= firth_batch_size)
            & ~jnp.any(masked_dense)
        )
        path = jnp.where(paired, jnp.int32(2), (compact_count > 0).astype(jnp.int32))
        return jax.lax.switch(
            path,
            (
                compute_unsplit_path,
                lambda _: compute_split_path(paired=False),
                lambda _: compute_split_path(paired=True),
            ),
            None,
        )
    return jax.lax.cond(
        compact_count > 0,
        lambda _: compute_split_path(paired=False),
        compute_unsplit_path,
        None,
    )
