"""CPU checks for sequential Firth source reuse and independent sample selection."""

from __future__ import annotations

import contextvars
import dataclasses

import jax
import numpy as np
import numpy.typing as npt
import pytest

from g.backend import contracts, packed8_cache, transport


def selected(samples: list[int]) -> contracts.DeviceCompressedTransferSelection:
    """Return a persistent indexed selection."""
    selection = transport.prepare_compressed_transfer_selection(
        source_sample_count=4,
        selected_sample_count=len(samples),
        selection_start=None,
        selected_sample_indices=np.asarray(samples, dtype=np.uint32),
    )
    assert selection is not None
    return selection


def source() -> contracts.DeviceSharedSourceBatch:
    """Return two variant rows with padding and no decode errors."""
    pairs = np.array(
        [
            [[255, 0], [0, 255], [0, 0], [169, 30]],
            [[9, 74], [0, 0], [255, 0], [56, 47]],
            [[255, 0], [255, 0], [255, 0], [255, 0]],
        ],
        dtype=np.uint8,
    )
    return contracts.DeviceSharedSourceBatch(
        packed_probability_pairs_by_variant=jax.device_put(pairs),
        statuses=jax.device_put(np.zeros(3, dtype=np.uint32)),
        logical_variant_count=2,
    )


@pytest.fixture
def selection(monkeypatch: pytest.MonkeyPatch) -> contracts.DeviceCompressedTransferSelection:
    def allow_cpu(indices: jax.Array) -> jax.Device:
        return next(iter(indices.devices()))

    monkeypatch.setattr(packed8_cache, "single_gpu_device", allow_cpu)
    return selected([0, 2])


class FirthTransport(transport.BackendTransport):
    """Use the real selector and replace only the compressed CUDA decoder."""

    collect_compressed_sparse_candidate_mask = True
    retain_compressed_imputed_dosage_square_sum = False

    def prepare_shared_source(
        self,
        compressed_slab: npt.NDArray[np.uint8],
        compressed_metadata: npt.NDArray[np.uint32],
        compute_variant_count: int,
        source_sample_count: int,
    ) -> contracts.DeviceSharedSourceBatch:
        assert compressed_slab.size == 16
        assert compressed_metadata.shape == (2, 4)
        assert compute_variant_count == 3 and source_sample_count == 4
        return source()


def test_contiguous_fill_then_indexed_reuse(selection: contracts.DeviceCompressedTransferSelection) -> None:
    """Reuse the complete source and compute fresh private moments for each group."""
    contiguous = transport.prepare_compressed_transfer_selection(
        source_sample_count=4, selected_sample_count=2, selection_start=1, selected_sample_indices=None
    )
    first_group = contracts.DeviceGroupState(association_state=None, compressed_transfer_selection=contiguous)
    second_group = contracts.DeviceGroupState(association_state=None, compressed_transfer_selection=selection)
    backend = FirthTransport()
    slab = np.zeros(16, dtype=np.uint8)
    metadata = np.zeros((2, 4), dtype=np.uint32)
    with packed8_cache.resident_packed8(maximum_bytes=36) as cache:
        assert packed8_cache.firth_source_cache() is None
        cache.share_firth_sources = True
        copied = contextvars.copy_context()
        assert isinstance(
            backend.transfer_compressed_batch(second_group, slab, metadata, 3, None, 0), transport.CompressedUpload
        )
        first = backend.resolve_genotypes(backend.transfer_compressed_batch(first_group, slab, metadata, 3, 1, 0))
        assert first.raw_packed8_statistics is not None
        np.testing.assert_array_equal(first.raw_packed8_statistics.dosage_sums, [765, 510, 0])
        assert first.sparse_candidate_mask is not None
        np.testing.assert_array_equal(first.sparse_candidate_mask, [True, True, False])
        first.genotype_mean.delete()
        assert backend.reuse_compressed_batch(second_group, 1, 2, 2, 3, 16) is None
        second = backend.reuse_compressed_batch(second_group, 1, 0, 2, 3, 16)
        assert second is not None and second.raw_packed8_statistics is not None
        np.testing.assert_array_equal(second.raw_packed8_statistics.dosage_sums, [510, 418, 0])
        changed = contracts.DeviceGroupState(association_state=None, compressed_transfer_selection=selected([1, 3]))
        third = backend.reuse_compressed_batch(changed, 1, 0, 2, 3, 16)
        assert third is not None and third.raw_packed8_statistics is not None
        np.testing.assert_array_equal(third.raw_packed8_statistics.dosage_sums, [397, 861, 0])
        assert third.sparse_candidate_mask is not None
        np.testing.assert_array_equal(third.sparse_candidate_mask, [False, True, False])
        assert cache.source_fills == 1 and cache.source_hits == 2
        assert cache.hits == cache.misses == 0
        assert cache.resident_bytes == 36
        assert isinstance(
            backend.transfer_compressed_batch(second_group, slab, metadata, 3, 1, 2), transport.CompressedUpload
        )
        assert backend.reuse_compressed_batch(second_group, 2, 0, 2, 3, 16) is None
        assert cache.resident_bytes == 0
    assert copied.run(packed8_cache.firth_source_cache) is None


def test_source_budget_and_identity(selection: contracts.DeviceCompressedTransferSelection) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=36) as cache:
        cache.share_firth_sources = True
        key = cache.source_key(selection, 1, 0, 2, 3, 16)
        assert key is not None and key.size == 36
        assert not cache.can_retain_source(dataclasses.replace(key, compute_variant_count=4))
        stored = source()
        stored.statuses.block_until_ready()
        cache.retain_source(key, dataclasses.replace(stored, logical_variant_count=3))
        assert not cache.resident_bytes
        cache.retain_source(key, stored)
        assert cache.resident_bytes == key.size
        assert cache.lookup_source(key) is stored
        for different in (
            dataclasses.replace(key, logical_variant_count=1),
            dataclasses.replace(key, compute_variant_count=4),
            dataclasses.replace(key, slab_size=12),
            dataclasses.replace(key, source_sample_count=5),
        ):
            assert cache.lookup_source(different) is None
            assert not cache.can_retain_source(different)
        stored.packed_probability_pairs_by_variant.delete()
        assert cache.lookup_source(key) is None
        assert cache.can_retain_source(key) and cache.resident_bytes == 0
        cache.retain_source(key, source())
    assert cache.resident_bytes == 0 and cache.lookup_source(key) is None


def test_full_source_limit_is_independent_of_budget(selection: contracts.DeviceCompressedTransferSelection) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=256 * 1024**2) as cache:
        cache.share_firth_sources = True
        full = dataclasses.replace(selection, source_sample_count=4094)
        key = cache.source_key(full, 1, 0, 16384, 16384, 16)
        assert key is not None and key.size == 128 * 1024**2
        assert cache.can_retain_source(key)
        assert not cache.can_retain_source(dataclasses.replace(key, source_sample_count=4095))


def test_bad_status_never_served(
    selection: contracts.DeviceCompressedTransferSelection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defer pending entries and invalidate failed rows without serving them."""
    with packed8_cache.resident_packed8(maximum_bytes=36) as cache:
        cache.share_firth_sources = True
        key = cache.source_key(selection, 1, 0, 2, 3, 16)
        assert key is not None
        statuses = jax.device_put(np.array([0, 4, 0], dtype=np.uint32)).block_until_ready()
        cache.retain_source(key, dataclasses.replace(source(), statuses=statuses))
        with monkeypatch.context() as pending:
            pending.setattr(packed8_cache, "array_is_ready", lambda _: False)
            assert cache.lookup_source(key) is None
            assert cache.resident_bytes == key.size
        with pytest.raises(ValueError, match="invalid packed8"):
            cache.lookup_source(key)
        assert cache.resident_bytes == cache.source_hits == 0


def test_private_selection() -> None:
    """Verify exact integer moments, source order, invalid indices and neutral padding."""
    baseline = source()
    backend = FirthTransport()
    original = np.asarray(baseline.packed_probability_pairs_by_variant).copy()
    for indices in [[1, 3], [2, 0], [0, 1, 2], [3, 1], [0, 4]]:
        group = contracts.DeviceGroupState(association_state=None, compressed_transfer_selection=selected(indices))
        batch = backend.select_shared_source(group, baseline)
        statistics = batch.raw_packed8_statistics
        assert statistics is not None and batch.sparse_candidate_mask is not None
        expected = original[:, np.minimum(indices, 3), :].astype(np.uint64)
        if 4 in indices:
            expected[:, -1] = [255, 0]
        raw = 510 - 2 * expected[:, :, 0] - expected[:, :, 1]
        np.testing.assert_array_equal(batch.genotype_values, expected)
        np.testing.assert_array_equal(statistics.dosage_sums, raw.sum(axis=1))
        np.testing.assert_array_equal(statistics.dosage_square_sums, (raw * raw).sum(axis=1))
        np.testing.assert_array_equal(statistics.statuses, [1024, 1024, 0] if 4 in indices else [0, 0, 0])
        np.testing.assert_array_equal(baseline.packed_probability_pairs_by_variant, original)
        assert not baseline.packed_probability_pairs_by_variant.is_deleted()
