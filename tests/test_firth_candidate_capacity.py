"""Exercise the packaged Firth capacity at the dispatch and host boundaries."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import tests.numerical
import tests.test_regenie2_binary_pipeline as pipeline
from g import types
from g.backend import contracts, materialization
from g.compute.common import result as association_result
from g.compute.regenie2_binary.variant_major_correction import fixed_capacity

CHUNK_WIDTH = 16_384
PER_TRAIT_CAPACITY = 1_024


@pytest.mark.parametrize(
    ("candidate_counts", "logical_width"),
    [
        ((1_023,), CHUNK_WIDTH),
        ((1_024,), CHUNK_WIDTH),
        ((1_025,), CHUNK_WIDTH),
        ((CHUNK_WIDTH,), CHUNK_WIDTH),
        ((1_536, 512), CHUNK_WIDTH),
        ((1_536, 513), CHUNK_WIDTH),
        ((37,), 37),
    ],
)
def test_firth_capacity_and_host_rejection(candidate_counts: tuple[int, ...], logical_width: int) -> None:
    """Select known score lanes, fit them and reject overflow before emitting host rows."""
    trait_count = len(candidate_counts)
    fixture = (
        pipeline.build_firth_pipeline_fixture() if trait_count == 1 else pipeline.build_reordered_multi_trait_fixture()
    )
    config = pipeline.build_binary_kernel_config(candidate_capacity=PER_TRAIT_CAPACITY, batch_size=512)
    prepared = pipeline.prepare_firth_pipeline(fixture=fixture, kernel_config=config)
    # Repeat a well-conditioned dense genotype. A controlled score mask decouples
    # the exact number of selected lanes from floating-point threshold rounding.
    genotypes = np.repeat(fixture.genotype_matrix_by_variant[:1], CHUNK_WIDTH, axis=0)
    selected = np.arange(CHUNK_WIDTH) < np.asarray(candidate_counts)[:, None]
    codes = np.where(
        selected, types.BinaryCorrectionCode.FIRTH_SUCCESS.value, types.BinaryCorrectionCode.SCORE_SUCCESS.value
    ).astype(np.uint8)
    scores = association_result.AssociationResult(
        beta=jnp.zeros(selected.shape, dtype=jnp.float64),
        standard_error=jnp.ones(selected.shape, dtype=jnp.float64),
        chi_squared=jnp.zeros(selected.shape, dtype=jnp.float64),
        log10_p_value=jnp.zeros(selected.shape, dtype=jnp.float64),
        correction_code=jnp.asarray(codes, dtype=jnp.uint8),
    )
    corrected = fixed_capacity.compute_static_capacity_corrections_multi_firth_variant_major(
        chromosome_state=prepared.chromosome_state,
        genotype_values_by_variant=jnp.asarray(genotypes, dtype=jnp.float32),
        genotype_is_packed8=False,
        result=scores,
        firth_se=False,
        kernel_config=config.chunk_config,
        sparse_candidate_mask=jnp.zeros(CHUNK_WIDTH, dtype=jnp.bool_),
        native_genotype_mean=jnp.asarray(genotypes.mean(axis=1), dtype=jnp.float32),
    )
    device_batch: contracts.DeviceAssociationBatch = contracts.AssociationBatch(
        association=corrected.association,
        raw_packed8_statistics=None,
        firth_candidate_count=corrected.firth_candidate_count,
        firth_candidate_capacity=corrected.firth_candidate_capacity,
    )
    count = sum(candidate_counts)
    capacity = PER_TRAIT_CAPACITY * trait_count
    assert int(np.asarray(corrected.firth_candidate_count)) == count
    assert corrected.firth_candidate_capacity == capacity
    if count > capacity:
        message = rf"candidate count {count} exceeded.*capacity of {capacity}.*firth_candidate_capacity"
        with pytest.raises(ValueError, match=message):
            materialization.materialize_batch(
                device_batch, active_trait_indices=None, logical_variant_count=logical_width
            )
        return

    output = materialization.materialize_batch(
        device_batch, active_trait_indices=None, logical_variant_count=logical_width
    )
    assert output.association.correction_code is not None
    np.testing.assert_array_equal(output.association.correction_code, codes[:, :logical_width], strict=True)
    for trait_index, selected_count in enumerate(candidate_counts):
        reference = pipeline.compute_firth_reference(
            prepared=prepared, trait_index=trait_index, variant_index=0, sparse_correction=False
        )
        for statistic, expected_value, score_value, tolerance in (
            (output.association.beta, reference.beta, 0.0, pipeline.FIRTH_BETA_ABSOLUTE_TOLERANCE),
            (
                output.association.standard_error,
                reference.standard_error,
                1.0,
                pipeline.FIRTH_STANDARD_ERROR_ABSOLUTE_TOLERANCE,
            ),
            (
                output.association.chi_squared,
                reference.chi_squared,
                0.0,
                pipeline.FIRTH_CHI_SQUARED_ABSOLUTE_TOLERANCE,
            ),
            (
                output.association.log10_p_value,
                reference.log10_p_value,
                0.0,
                pipeline.FIRTH_LOG10_P_VALUE_ABSOLUTE_TOLERANCE,
            ),
        ):
            assert statistic.dtype == np.float64
            assert statistic.shape == (trait_count, logical_width)
            tests.numerical.assert_absolute_difference_less_than(
                statistic[trait_index, :selected_count], np.full(selected_count, expected_value), tolerance
            )
            np.testing.assert_array_equal(
                statistic[trait_index, selected_count:], np.full(logical_width - selected_count, score_value)
            )
