"""Check adaptive packed8 selection and logical output order without a CUDA device."""

from __future__ import annotations

import unittest.mock

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

import tests.test_jax_backend
import tests.test_regenie2_binary
import tests.test_regenie2_linear
from g import jax_backend
from g.backend import contracts, packed8_cache, transport
from g.compute.common import compressed_genotype
from g.compute.regenie2_binary import state as binary_state
from g.compute.regenie2_linear import state as linear_state

LOGICAL_ROWS = 16_384
COMPACT_ROWS = 13_312
SAMPLE_COUNT = 16
SLAB = np.arange(16, dtype=np.uint8)


def scheduled_metadata(count: int) -> npt.NDArray[np.uint32]:
    """Use every slot and put its repeated references in shuffled logical order."""
    metadata = np.zeros((LOGICAL_ROWS, 4), dtype=np.uint32)
    metadata[:count, 1] = 4
    metadata[:, 2] = np.arange(LOGICAL_ROWS, dtype=np.uint32)
    metadata[:, 3] = np.random.default_rng(123).permutation(np.arange(LOGICAL_ROWS, dtype=np.uint32) % count)
    return metadata


def compressed_group() -> contracts.DeviceGroupState[None]:
    """Prepare an indexed selection with duplicates and nontrivial order."""
    selection = transport.prepare_compressed_transfer_selection(
        source_sample_count=SAMPLE_COUNT + 1,
        selected_sample_count=SAMPLE_COUNT,
        selection_start=None,
        selected_sample_indices=np.arange(SAMPLE_COUNT, dtype=np.uint32)[::-1] % (SAMPLE_COUNT - 1),
    )
    return contracts.DeviceGroupState(None, selection)


@pytest.mark.parametrize("physical_count", [1, 13_311, 13_312, 13_313, 14_336, 16_384])
def test_compact_only_for_full_score_batches(physical_count: int) -> None:
    """Only score-only backends may compact when enough physical slots are unused."""
    metadata = scheduled_metadata(physical_count)
    group = compressed_group()
    for backend in (
        tests.test_jax_backend.build_linear_backend(),
        tests.test_jax_backend.build_binary_score_backend(),
        tests.test_jax_backend.build_firth_backend(),
    ):
        upload = backend.transfer_compressed_batch(group, SLAB, metadata, LOGICAL_ROWS)
        assert isinstance(upload, transport.CompressedUpload)
        eligible = physical_count <= COMPACT_ROWS and not isinstance(backend, jax_backend.BinaryFirthJaxBackend)
        assert upload.compute_variant_count == (COMPACT_ROWS if eligible else LOGICAL_ROWS)
        assert upload.selection is group.compressed_transfer_selection
        np.testing.assert_array_equal(upload.metadata, metadata, strict=True)
        if eligible:
            with pytest.raises(ValueError, match="restore logical order"):
                backend.resolve_genotypes(upload)


def test_other_schedules_keep_logical_width() -> None:
    """Keep conventional metadata, tails, unexpected slots and different padding on the normal path."""
    backend = tests.test_jax_backend.build_linear_backend()
    group = compressed_group()
    metadata = scheduled_metadata(1)
    populated = metadata.copy()
    populated[COMPACT_ROWS, 1] = 4
    outlier = metadata.copy()
    outlier[123, 3] = np.iinfo(np.uint32).max
    for schedule in (metadata[:, :3], metadata[:-1], populated, outlier):
        upload = backend.transfer_compressed_batch(group, SLAB, schedule, LOGICAL_ROWS)
        assert isinstance(upload, transport.CompressedUpload)
        assert upload.compute_variant_count == LOGICAL_ROWS
    padded = backend.transfer_compressed_batch(group, SLAB, metadata, 2 * LOGICAL_ROWS)
    assert isinstance(padded, transport.CompressedUpload)
    assert padded.compute_variant_count == 2 * LOGICAL_ROWS


def test_cache_uses_logical_width_even_without_room() -> None:
    """An enabled cache must always invoke the ordinary decoder on cache bypass."""
    backend = tests.test_jax_backend.build_binary_score_backend()
    metadata = scheduled_metadata(COMPACT_ROWS)
    group = compressed_group()
    with (
        packed8_cache.resident_packed8(maximum_bytes=1),
        unittest.mock.patch.object(
            compressed_genotype, "decode_packed8_deflate_batch", side_effect=RuntimeError("decoder reached")
        ) as decode,
        pytest.raises(RuntimeError, match="decoder reached"),
    ):
        backend.transfer_compressed_batch(group, SLAB, metadata, LOGICAL_ROWS)
    assert decode.call_args.kwargs["compute_variant_count"] == LOGICAL_ROWS


def test_compact_decoder_shapes() -> None:
    """Keep a status for every logical checksum including repeated references."""
    upload = tests.test_jax_backend.build_linear_backend().transfer_compressed_batch(
        compressed_group(), SLAB, scheduled_metadata(COMPACT_ROWS), LOGICAL_ROWS
    )
    assert isinstance(upload, transport.CompressedUpload)
    selection = upload.selection

    def decode(width: int, *, sparse: bool) -> compressed_genotype.DecodedPacked8DeflateBatch:
        return compressed_genotype.decode_packed8_deflate_batch(
            upload.slab,
            upload.metadata,
            selection.selected_sample_indices,
            source_sample_count=selection.source_sample_count,
            selected_sample_count=selection.selected_sample_count,
            selection_start=selection.selection_start,
            compute_variant_count=width,
            retain_imputed_dosage_square_sum=True,
            collect_sparse_candidate_mask=sparse,
        )

    geometry = jax.eval_shape(lambda: decode(COMPACT_ROWS, sparse=False))
    assert geometry.packed_probability_pairs_by_variant.shape == (COMPACT_ROWS, SAMPLE_COUNT, 2)
    assert geometry.raw_packed8_statistics.dosage_sums.shape == (COMPACT_ROWS,)
    assert geometry.raw_packed8_statistics.dosage_square_sums.shape == (COMPACT_ROWS,)
    assert geometry.raw_packed8_statistics.statuses.shape == (LOGICAL_ROWS,)
    with pytest.raises(ValueError, match="geometry"):
        jax.eval_shape(lambda: decode(COMPACT_ROWS, sparse=True))
    with pytest.raises(ValueError, match="geometry"):
        jax.eval_shape(lambda: decode(COMPACT_ROWS - 1, sparse=False))


@pytest.mark.parametrize("linear", [False, True])
def test_compact_score_preserves_order_and_logical_statuses(*, linear: bool) -> None:
    """Mock decoding only, then compare score outputs to an explicitly expanded reference."""
    random = np.random.default_rng(57)
    metadata = scheduled_metadata(COMPACT_ROWS - 1)
    slots = metadata[:, 3]
    raw = random.integers(0, 511, size=(COMPACT_ROWS, SAMPLE_COUNT), dtype=np.uint32)
    raw[0] = 0
    raw[1] = 510
    packed = np.stack([(510 - raw) // 2, (510 - raw) % 2], axis=2).astype(np.uint8)
    sums = np.sum(raw, axis=1, dtype=np.uint64)
    squares = np.sum(raw * raw, axis=1, dtype=np.uint64)
    statuses = metadata[:, 2]

    def decoded(indices: npt.NDArray[np.uint32]) -> compressed_genotype.DecodedPacked8DeflateBatch:
        return compressed_genotype.build_decoded_packed8_batch(
            packed_probability_pairs_by_variant=jax.device_put(packed[indices]),
            raw_dosage_sums=jax.device_put(sums[indices]),
            raw_dosage_square_sums=jax.device_put(squares[indices]),
            sparse_candidate_mask=None,
            statuses=jax.device_put(statuses),
            selected_sample_count=SAMPLE_COUNT,
            retain_imputed_dosage_square_sum=linear,
        )

    matrix = jnp.asarray(random.normal(size=(4, SAMPLE_COUNT)) * 0.01, dtype=jnp.float32)
    physical = decoded(np.arange(COMPACT_ROWS, dtype=np.uint32))
    expanded = transport.device_genotype_batch_from_decoded(decoded(slots))

    def compute(batch: transport.TransferredGenotypes) -> contracts.DeviceAssociationBatch:
        if linear:
            state = linear_state.Regenie2MultiLinearChromosomeState(
                jnp.zeros((1, 3), dtype=jnp.float32),
                matrix,
                jnp.ones(1, dtype=jnp.float32),
                jnp.asarray(SAMPLE_COUNT - 3, dtype=jnp.float32),
            )
            return tests.test_jax_backend.build_linear_backend().compute_batch(state, batch)
        binary = binary_state.Regenie2MultiBinaryScoreChromosomeState(
            matrix, jnp.full((1, SAMPLE_COUNT), 0.25, dtype=jnp.float32), jnp.ones(1, dtype=jnp.bool_)
        )
        return tests.test_jax_backend.build_binary_score_backend().compute_batch(binary, batch)

    with (
        jax.disable_jit(),
        unittest.mock.patch.object(compressed_genotype, "decode_packed8_deflate_batch", return_value=physical),
    ):
        upload = tests.test_jax_backend.build_binary_score_backend().transfer_compressed_batch(
            compressed_group(), SLAB, metadata, LOGICAL_ROWS
        )
        observed = compute(upload)
        reference = compute(expanded)
    assert observed.raw_packed8_statistics is not None
    np.testing.assert_array_equal(observed.raw_packed8_statistics.statuses, statuses, strict=True)
    # Changing matrix width can change the floating-point reduction order.
    # Use the strictest existing score tolerance for every floating-point field.
    tolerance = (
        min(
            tests.test_regenie2_linear.LINEAR_BETA_ABSOLUTE_TOLERANCE,
            tests.test_regenie2_linear.LINEAR_STANDARD_ERROR_ABSOLUTE_TOLERANCE,
            tests.test_regenie2_linear.LINEAR_CHI_SQUARED_ABSOLUTE_TOLERANCE,
            tests.test_regenie2_linear.LINEAR_LOG10_P_VALUE_ABSOLUTE_TOLERANCE,
        )
        if linear
        else min(
            tests.test_regenie2_binary.BINARY_PACKED_BETA_ABSOLUTE_TOLERANCE,
            tests.test_regenie2_binary.BINARY_PACKED_STANDARD_ERROR_ABSOLUTE_TOLERANCE,
            tests.test_regenie2_binary.BINARY_PACKED_CHI_SQUARED_ABSOLUTE_TOLERANCE,
            tests.test_regenie2_binary.BINARY_PACKED_LOG10_P_VALUE_ABSOLUTE_TOLERANCE,
        )
    )
    for expected, actual in zip(jax.tree.leaves(reference), jax.tree.leaves(observed), strict=True):
        if np.issubdtype(expected.dtype, np.floating):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance, strict=True)
        else:
            np.testing.assert_array_equal(actual, expected, strict=True)
