"""Fixed-capacity Firth correction kernels for variant-major binary chunks."""

from __future__ import annotations

import functools
import typing

import jax
import jax.numpy as jnp

from g import types
from g.compute.regenie2_binary import candidates as regenie2_binary_candidate_planning
from g.compute.regenie2_binary import config as regenie2_binary_config
from g.compute.regenie2_binary import correction as regenie2_binary_correction
from g.compute.regenie2_binary import result as regenie2_binary_result
from g.compute.regenie2_binary import state as regenie2_binary_state
from g.compute.regenie2_binary.firth.batch import compute as regenie2_binary_firth_batch_compute
from g.compute.regenie2_binary.firth.batch import prepare as regenie2_binary_firth_batch_prepare

if typing.TYPE_CHECKING:
    from g.compute.regenie2_binary.firth import types as regenie2_binary_firth_types


def merge_fixed_capacity_firth_result(
    *,
    result: regenie2_binary_result.Regenie2MultiBinaryScoreChunkResult,
    firth_result: regenie2_binary_firth_types.FirthVariantResult,
    lanes: regenie2_binary_candidate_planning.FirthCandidateLaneInputs,
    genotype_flip_mask: jax.Array,
    candidate_capacity: int,
    firth_se: bool,
) -> regenie2_binary_result.Regenie2MultiBinaryScoreChunkResult:
    """Merge active fixed-capacity candidate results and drop padded lanes."""
    active_flat_positions = jnp.arange(candidate_capacity, dtype=jnp.int32)
    active_merge_mask = lanes.flat_active_mask[:candidate_capacity]
    active_trait_indices = jnp.where(
        active_merge_mask,
        lanes.flat_trait_indices[:candidate_capacity],
        jnp.asarray(result.beta.shape[0], dtype=jnp.int32),
    )
    active_variant_indices = lanes.flat_variant_indices[:candidate_capacity]
    return regenie2_binary_correction.merge_firth_variant_result_into_multi_chunk(
        result=result,
        firth_result=firth_result,
        active_flat_positions=active_flat_positions,
        active_merge_mask=active_merge_mask,
        active_trait_indices=active_trait_indices,
        active_variant_indices=active_variant_indices,
        genotype_flip_mask=genotype_flip_mask,
        firth_se=firth_se,
    )


@functools.partial(
    jax.jit,
    static_argnames=("firth_se", "kernel_config", "genotype_is_packed8"),
    donate_argnames=("result",),
)
def compute_static_capacity_corrections_multi_firth_variant_major(
    *,
    chromosome_state: regenie2_binary_state.Regenie2MultiBinaryFirthChromosomeState,
    genotype_values_by_variant: jax.Array,
    genotype_is_packed8: bool,
    result: regenie2_binary_result.Regenie2MultiBinaryScoreChunkResult,
    firth_se: bool,
    kernel_config: regenie2_binary_config.BinaryChunkConfig,
    sparse_candidate_mask: jax.Array,
    native_genotype_mean: jax.Array,
) -> regenie2_binary_result.CorrectedMultiBinaryScoreChunkResult:
    """Apply one hard-capacity correction without host candidate-count synchronization."""
    candidate_mask = result.correction_code == types.BinaryCorrectionCode.FIRTH_SUCCESS.value
    candidate_capacity = (
        min(kernel_config.firth_candidate.candidate_capacity, genotype_values_by_variant.shape[0])
        * result.beta.shape[0]
    )

    firth_batch_size = min(kernel_config.firth_candidate.batch_size, candidate_capacity)
    selected_rows = regenie2_binary_firth_batch_prepare.select_multi_firth_candidate_rows(
        genotype_values_by_variant=genotype_values_by_variant,
        genotype_is_packed8=genotype_is_packed8,
        candidate_mask=candidate_mask,
        candidate_capacity=candidate_capacity,
        firth_batch_size=firth_batch_size,
    )
    candidate_inputs = regenie2_binary_firth_batch_prepare.prepare_scalar_firth_candidate_batch(
        chromosome_state=chromosome_state,
        selected_rows=selected_rows,
        sparse_candidate_mask=sparse_candidate_mask,
        # With up to two CUDA batches, keep selection order and avoid
        # classifying and permuting the entire padded genotype matrix.
        # Larger plans still group difficult dense solves to limit long tails.
        order_candidates=candidate_capacity
        > firth_batch_size * (2 if kernel_config.approximate_firth.use_cuda_components else 1),
        kernel_config=kernel_config,
        native_genotype_mean=native_genotype_mean,
    )
    firth_result = regenie2_binary_firth_batch_compute.compute_scalar_firth_multi_variantwise_fixed_batches(
        candidate_inputs=candidate_inputs,
        fallback_count=selected_rows.candidate_count,
        firth_batch_size=firth_batch_size,
        kernel_config=kernel_config,
    )
    corrected_result = merge_fixed_capacity_firth_result(
        result=result,
        firth_result=firth_result,
        lanes=candidate_inputs.lanes,
        genotype_flip_mask=candidate_inputs.genotype_flip_mask,
        candidate_capacity=candidate_capacity,
        firth_se=firth_se,
    )
    return regenie2_binary_result.CorrectedMultiBinaryScoreChunkResult(
        association=corrected_result,
        firth_candidate_count=selected_rows.candidate_count,
        firth_candidate_capacity=candidate_capacity,
    )
