"""Candidate planning helpers for REGENIE step 2 binary Firth fallback."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from g.compute.common import genotype as compute_genotype
from g.compute.regenie2_binary import config as regenie2_binary_config

JAX_INT32_INDEX_MAXIMUM = 2_147_483_647


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FirthBatchPlan:
    """Flat candidate lanes padded to a whole number of solver batches.

    Attributes:
        flat_indices: Candidate positions in the flattened trait-major score array.
        flat_active_mask: Active positions in the padded selection.
        candidate_count: Full count before truncation, used to detect overflow on materialization.

    """

    flat_indices: jax.Array
    flat_active_mask: jax.Array
    candidate_count: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FirthCandidateLaneInputs:
    """Common fixed-shape candidate-lane inputs after lane ordering.

    Attributes:
        flat_trait_indices: Trait indices matching each flattened candidate lane.
        flat_variant_indices: Variant indices matching each flattened candidate lane.
        flat_active_mask: Active-lane mask in flattened batch order.
        phenotype_matrix: Trait-major phenotype vectors shared by candidate lanes.

    """

    flat_trait_indices: jax.Array
    flat_variant_indices: jax.Array
    flat_active_mask: jax.Array
    phenotype_matrix: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ScalarFirthCandidateBatchInputs:
    """Fixed-shape candidate inputs retained by the scalar Firth solver.

    Attributes:
        lanes: Common candidate indices, activity, and phenotypes.
        genotype_matrix_by_variant: Residualized candidate genotypes.
        carrier_sample_mask: Carrier samples in the solver's allele orientation.
        genotype_flip_mask: Whether corrected beta signs need restoration.
        sparse_correction_mask: Whether lanes use carrier-only correction.
        null_firth_offset_matrix: Trait-major null Firth offsets shared by candidate lanes.
        full_null_deviance: Lane-specific full-sample null deviances.
        null_failed_mask: Whether lane-specific null Firth fitting failed.

    """

    lanes: FirthCandidateLaneInputs
    genotype_matrix_by_variant: jax.Array
    carrier_sample_mask: jax.Array
    genotype_flip_mask: jax.Array
    sparse_correction_mask: jax.Array
    null_firth_offset_matrix: jax.Array
    full_null_deviance: jax.Array
    null_failed_mask: jax.Array


def build_compact_int32_indices(active_mask: jax.Array, capacity: int) -> jax.Array:
    """Compact true-mask positions into a fixed-capacity int32 index vector."""
    if active_mask.ndim != 1:
        message = "Index compaction requires a one-dimensional mask."
        raise ValueError(message)
    if capacity <= 0:
        message = "Index compaction capacity must be positive."
        raise ValueError(message)
    if active_mask.size > JAX_INT32_INDEX_MAXIMUM or capacity > JAX_INT32_INDEX_MAXIMUM:
        message = "Index compaction exceeds the JAX int32 index domain."
        raise ValueError(message)
    source_indices = jnp.arange(active_mask.size, dtype=jnp.int32)
    compact_positions = jnp.cumsum(active_mask, dtype=jnp.int32) - 1
    dropped_position = jnp.asarray(capacity, dtype=jnp.int32)
    scatter_positions = jnp.where(active_mask, compact_positions, dropped_position)
    return jnp.zeros((capacity,), dtype=jnp.int32).at[scatter_positions].set(source_indices, mode="drop")


def compute_firth_pre_dispatch_mask_without_mask(
    genotype_matrix_by_variant: jax.Array,
    phenotype_vector: jax.Array,
) -> jax.Array:
    """Identify variants with obvious case-control allele-count separation."""
    case_mask = phenotype_vector > regenie2_binary_config.BINARY_CASE_THRESHOLD
    control_mask = phenotype_vector < regenie2_binary_config.BINARY_CASE_THRESHOLD
    case_mask_float = case_mask.astype(genotype_matrix_by_variant.dtype)
    control_mask_float = control_mask.astype(genotype_matrix_by_variant.dtype)
    case_sample_count = jnp.sum(case_mask_float)
    control_sample_count = jnp.sum(control_mask_float)
    case_allele_count = genotype_matrix_by_variant @ case_mask_float
    control_allele_count = genotype_matrix_by_variant @ control_mask_float
    case_reference_allele_count = compute_genotype.ALLELE_COUNT_MULTIPLIER * case_sample_count - case_allele_count
    control_reference_allele_count = (
        compute_genotype.ALLELE_COUNT_MULTIPLIER * control_sample_count - control_allele_count
    )
    return (
        (case_allele_count <= 0.0)
        | (control_allele_count <= 0.0)
        | (case_reference_allele_count <= 0.0)
        | (control_reference_allele_count <= 0.0)
    )


def compute_multi_firth_pre_dispatch_mask_without_mask(
    genotype_matrix_by_lane: jax.Array,
    phenotype_matrix: jax.Array,
    flat_trait_indices: jax.Array,
) -> jax.Array:
    """Identify lane-specific separation candidates for multi-trait Firth correction."""

    def compute_one_lane(genotype_vector: jax.Array, trait_index: jax.Array) -> jax.Array:
        return compute_firth_pre_dispatch_mask_without_mask(
            genotype_matrix_by_variant=genotype_vector[None, :],
            phenotype_vector=jnp.take(phenotype_matrix, trait_index, axis=0),
        )[0]

    return jax.vmap(compute_one_lane)(genotype_matrix_by_lane, flat_trait_indices)


def build_device_firth_batch_plan(
    fallback_mask: jax.Array,
    candidate_capacity: int,
    firth_batch_size: int,
) -> FirthBatchPlan:
    """Build fixed-shape Firth index batches on device."""
    if candidate_capacity <= 0:
        message = "Firth candidate capacity must be positive."
        raise ValueError(message)
    if firth_batch_size <= 0:
        message = "Firth batch size must be positive."
        raise ValueError(message)
    if fallback_mask.size > JAX_INT32_INDEX_MAXIMUM:
        message = "Firth fallback mask exceeds the JAX int32 index domain."
        raise ValueError(message)
    max_batch_count = (candidate_capacity + firth_batch_size - 1) // firth_batch_size
    padded_variant_count = max_batch_count * firth_batch_size
    if padded_variant_count > JAX_INT32_INDEX_MAXIMUM:
        message = "Padded Firth candidate count exceeds the JAX int32 index domain."
        raise ValueError(message)
    fallback_index_vector = build_compact_int32_indices(fallback_mask, candidate_capacity)
    candidate_count = jnp.sum(fallback_mask, dtype=jnp.int32)
    active_mask = jnp.arange(candidate_capacity, dtype=jnp.int32) < candidate_count
    padding = (0, padded_variant_count - candidate_capacity)
    return FirthBatchPlan(
        flat_indices=jnp.pad(fallback_index_vector, padding, constant_values=0),
        flat_active_mask=jnp.pad(active_mask, padding, constant_values=False),
        candidate_count=candidate_count,
    )


def build_firth_candidate_bucket_order(
    *,
    flat_active_mask: jax.Array,
    heuristic_firth_mask: jax.Array,
) -> jax.Array:
    """Build a stable regular, heuristic, inactive lane order without a full sort."""
    candidate_count = flat_active_mask.shape[0]
    if candidate_count > JAX_INT32_INDEX_MAXIMUM:
        message = "Firth candidate bucket exceeds the JAX int32 index domain."
        raise ValueError(message)
    heuristic_active_mask = flat_active_mask & heuristic_firth_mask
    if heuristic_active_mask.ndim != 1:
        message = "Index compaction requires a one-dimensional mask."
        raise ValueError(message)
    if candidate_count <= 0:
        message = "Index compaction capacity must be positive."
        raise ValueError(message)
    active_prefix_count = jnp.cumsum(flat_active_mask, dtype=jnp.int32)
    heuristic_prefix_count = jnp.cumsum(heuristic_active_mask, dtype=jnp.int32)
    active_count = active_prefix_count[-1]
    regular_count = active_count - heuristic_prefix_count[-1]
    source_indices = jnp.arange(candidate_count, dtype=jnp.int32)
    regular_positions = active_prefix_count - heuristic_prefix_count - 1
    heuristic_positions = regular_count + heuristic_prefix_count - 1
    # Subtract before adding the active count to stay inside the int32 index domain.
    inactive_positions = active_count + (source_indices - active_prefix_count)
    scatter_positions = jnp.where(
        flat_active_mask,
        jnp.where(
            heuristic_active_mask,
            heuristic_positions,
            regular_positions,
        ),
        inactive_positions,
    )
    return jnp.zeros((candidate_count,), dtype=jnp.int32).at[scatter_positions].set(source_indices)


def reorder_firth_candidate_lane_inputs(
    lanes: FirthCandidateLaneInputs,
    sort_order: jax.Array,
) -> FirthCandidateLaneInputs:
    """Reorder common candidate-lane inputs with one device order."""
    return FirthCandidateLaneInputs(
        flat_trait_indices=jnp.take(lanes.flat_trait_indices, sort_order, axis=0),
        flat_variant_indices=jnp.take(lanes.flat_variant_indices, sort_order, axis=0),
        flat_active_mask=jnp.take(lanes.flat_active_mask, sort_order, axis=0),
        phenotype_matrix=lanes.phenotype_matrix,
    )


def group_scalar_firth_candidate_batch_inputs(
    *,
    candidate_inputs: ScalarFirthCandidateBatchInputs,
    heuristic_firth_mask: jax.Array,
) -> ScalarFirthCandidateBatchInputs:
    """Group likely long-running scalar Firth lanes before fixed-size batching."""
    sort_order = build_firth_candidate_bucket_order(
        flat_active_mask=candidate_inputs.lanes.flat_active_mask,
        heuristic_firth_mask=heuristic_firth_mask,
    )
    return ScalarFirthCandidateBatchInputs(
        lanes=reorder_firth_candidate_lane_inputs(candidate_inputs.lanes, sort_order),
        genotype_matrix_by_variant=jnp.take(candidate_inputs.genotype_matrix_by_variant, sort_order, axis=0),
        carrier_sample_mask=jnp.take(candidate_inputs.carrier_sample_mask, sort_order, axis=0),
        genotype_flip_mask=jnp.take(candidate_inputs.genotype_flip_mask, sort_order, axis=0),
        sparse_correction_mask=jnp.take(candidate_inputs.sparse_correction_mask, sort_order, axis=0),
        null_firth_offset_matrix=candidate_inputs.null_firth_offset_matrix,
        full_null_deviance=jnp.take(candidate_inputs.full_null_deviance, sort_order, axis=0),
        null_failed_mask=jnp.take(candidate_inputs.null_failed_mask, sort_order, axis=0),
    )
