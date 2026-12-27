"""CPU-safe checks of the resident packed8 cache using real JAX buffers."""

from __future__ import annotations

import contextvars
import dataclasses

import jax
import numpy as np
import pytest

import tests.test_jax_backend
import tests.test_regenie2_binary_pipeline
from g.backend import contracts, packed8_cache, transport
from g.compute.common import compressed_genotype

BATCH_BYTES = 4 * (2 * 5 + 37)


class DecodeRequest:
    """Generate distinguishable JAX batches without requiring CUDA or nvCOMP."""

    def __init__(self) -> None:
        self.generation: int | None = None
        self.start = 0
        self.slab = np.arange(16, dtype=np.uint8)
        # Schedule in physical order, with one deduplicated member and a compute tail.
        self.metadata = np.asarray([[8, 4, 11, 1], [0, 3, 12, 0], [0, 0, 11, 1]], dtype=np.uint32)
        self.selection = contracts.DeviceCompressedTransferSelection(
            selected_sample_indices=jax.device_put(np.empty(0, dtype=np.uint32)),
            source_sample_count=8,
            selected_sample_count=5,
            selection_start=1,
        )
        self.compute_variant_count = 4
        self.status = 0
        self.dosage_sum = 255
        self.dosage_square_sum = 255**2
        self.calls: list[tuple[bool, bool]] = []

    def decode(
        self, *, retain_imputed_dosage_square_sum: bool, collect_sparse_candidate_mask: bool
    ) -> compressed_genotype.DecodedPacked8DeflateBatch:
        self.calls.append((retain_imputed_dosage_square_sum, collect_sparse_candidate_mask))
        count = self.compute_variant_count
        selected = self.selection.selected_sample_count
        return compressed_genotype.DecodedPacked8DeflateBatch(
            packed_probability_pairs_by_variant=jax.device_put(
                np.full((count, selected, 2), len(self.calls), np.uint8)
            ),
            genotype_mean=jax.device_put(
                np.ones(count, np.float64 if retain_imputed_dosage_square_sum else np.float32)
            ),
            imputed_dosage_square_sum=(
                jax.device_put(np.ones(count, np.float64)) if retain_imputed_dosage_square_sum else None
            ),
            sparse_candidate_mask=jax.device_put(np.ones(count, np.bool_)) if collect_sparse_candidate_mask else None,
            raw_packed8_statistics=compressed_genotype.Packed8RawStatistics(
                dosage_sums=jax.device_put(np.full(count, self.dosage_sum, np.uint64)),
                dosage_square_sums=jax.device_put(np.full(count, self.dosage_square_sum, np.uint64)),
                statuses=jax.device_put(np.full(count, self.status, np.uint32)),
                selected_sample_count=selected,
            ),
        )

    def prepare(self) -> packed8_cache.CacheEntry | None:
        return packed8_cache.prepare_cached_batch(
            index_generation=self.generation,
            variant_start=self.start,
            compressed_slab=self.slab,
            compressed_metadata=self.metadata,
            transfer_selection=self.selection,
            compute_variant_count=self.compute_variant_count,
        )

    def run(self, *, square: bool = False, sparse: bool = False) -> compressed_genotype.DecodedPacked8DeflateBatch:
        entry = self.prepare()
        if entry is None:
            decoded = self.decode(retain_imputed_dosage_square_sum=square, collect_sparse_candidate_mask=sparse)
        else:
            full = entry.decoded
            if full is None:
                full = self.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True)
                entry.fill(full, None)
            decoded = packed8_cache.select_operands(
                full, retain_imputed_dosage_square_sum=square, collect_sparse_candidate_mask=sparse
            )
        return jax.block_until_ready(decoded)


@pytest.fixture
def batch(monkeypatch: pytest.MonkeyPatch) -> DecodeRequest:
    def allow_cpu(indices: jax.Array) -> jax.Device:
        return next(iter(indices.devices()))

    monkeypatch.setattr(packed8_cache, "single_gpu_device", allow_cpu)
    return DecodeRequest()


@pytest.mark.parametrize("budget", [0, -1, True, 1.25])
def test_reject_invalid_budget(budget: int) -> None:
    with pytest.raises(ValueError, match="positive integer"), packed8_cache.resident_packed8(maximum_bytes=budget):
        pytest.fail("invalid budget was accepted")


def test_disabled_and_cpu_preserve_original_decode() -> None:
    assert not packed8_cache.cache_active()
    request = DecodeRequest()
    request.run(square=True)
    request.run(sparse=True)
    assert request.calls == [(True, False), (False, True)]
    if request.selection.selected_sample_indices.platform() == "cpu":
        with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
            request.run()
            assert cache.resident_bytes == 0
            assert request.calls[-1] == (False, False)


def test_reuse_across_traits_without_sharing_donated_vectors(batch: DecodeRequest) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        assert packed8_cache.cache_active()
        first = batch.run()
        assert first.imputed_dosage_square_sum is first.sparse_candidate_mask is None
        first.genotype_mean.delete()
        quantitative = batch.run(square=True)
        assert quantitative.imputed_dosage_square_sum is not None
        assert quantitative.sparse_candidate_mask is None
        quantitative.imputed_dosage_square_sum.delete()
        quantitative.genotype_mean.delete()
        firth = batch.run(sparse=True)
        assert firth.imputed_dosage_square_sum is None
        assert firth.sparse_candidate_mask is not None
        assert firth.packed_probability_pairs_by_variant is first.packed_probability_pairs_by_variant
        assert firth.raw_packed8_statistics is first.raw_packed8_statistics
        assert cache.hits == 2
        assert cache.misses == 1
        assert cache.resident_bytes == BATCH_BYTES
        assert batch.calls == [(True, True)]
    assert not packed8_cache.cache_active()
    assert cache.resident_bytes == 0
    assert cache.hits == 2
    batch.run()
    assert len(batch.calls) == 2


def test_schedule_uses_largest_physical_end_and_exact_input_bytes(batch: DecodeRequest) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=10 * BATCH_BYTES) as cache:
        batch.run()
        batch.slab[12:] = 88
        batch.run()
        assert cache.hits == 1
        # Equal metadata and checksums cannot establish equal compressed members.
        batch.slab[11] ^= np.uint8(1)
        batch.run()
        assert cache.hits == 1
        batch.run()
        assert cache.hits == 2
        batch.metadata[0, 2] += 1
        batch.run()
        batch.metadata[2, 3] = 0
        batch.run()
        batch.metadata = np.asarray([[0, 3, 11], [4, 3, 12], [8, 4, 13]], dtype=np.uint32)
        batch.run()
        assert cache.hits == 2
        assert cache.misses == 5


def test_geometry_device_and_selection_are_part_of_identity(
    batch: DecodeRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=10 * BATCH_BYTES) as cache:
        batch.run()
        batch.selection = dataclasses.replace(batch.selection, selection_start=0)
        batch.run()
        batch.selection = dataclasses.replace(batch.selection, selected_sample_count=4)
        batch.run()
        batch.selection = dataclasses.replace(batch.selection, source_sample_count=9)
        batch.run()
        batch.compute_variant_count = 5
        batch.run()
        batch.slab = batch.slab[:14]
        batch.run()
        monkeypatch.setattr(packed8_cache, "single_gpu_device", lambda _: object())
        batch.run()
        assert cache.hits == 0
        assert cache.misses == 7


def test_indexed_selection_and_invalid_geometry_bypass(batch: DecodeRequest) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        original = batch.selection
        batch.selection = dataclasses.replace(
            original, selection_start=-1, selected_sample_indices=jax.device_put(np.arange(5, dtype=np.uint32))
        )
        batch.run()
        batch.selection = dataclasses.replace(original, selection_start=5)
        batch.run()
        batch.selection = original
        batch.metadata[0, 0] = np.iinfo(np.uint32).max
        batch.run()
        batch.metadata[0, 0] = 8
        batch.slab = batch.slab[::-1]
        batch.run()
        assert batch.calls == [(False, False)] * 4
        assert cache.resident_bytes == 0


def test_native_miss_requires_an_absent_verified_range_without_space(batch: DecodeRequest) -> None:
    """Separate capacity misses from cache hits, pending decodes and fallback uploads."""
    batch.generation = 7
    selection = batch.selection
    bypass = packed8_cache.uncacheable_upload
    assert bypass(selection, 7, 0, 3, 4, 16) is None
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        cache.select_generation(7)
        assert bypass(selection, 7, 0, 3, 4, 16) is None
        assert batch.prepare() is not None
        assert bypass(selection, 7, 0, 3, 4, 16) is None
        assert bypass(selection, 8, 3, 3, 4, 16) is None
        assert bypass(selection, 7, 3, 5, 4, 16) is None
        indexed = dataclasses.replace(selection, selected_sample_indices=jax.device_put(np.arange(5, dtype=np.uint32)))
        assert bypass(indexed, 7, 3, 3, 4, 16) is None
        cache.share_firth_sources = True
        assert bypass(selection, 7, 3, 3, 4, 16) is None
        cache.share_firth_sources = False
        assert bypass(selection, 7, 3, 3, 4, 16) is cache
        assert cache.misses == 1
        # A refused native slot must leave the ordinary path to count its miss.
        batch.start = 3
        assert batch.prepare() is None
        assert cache.misses == 2 and cache.hits == 0 and cache.resident_bytes == BATCH_BYTES
        cache.record_miss()
        assert cache.misses == 3


def test_native_miss_preserves_byte_promotion_and_verified_hits(batch: DecodeRequest) -> None:
    """A full byte cache can still supply the first generation-verified range."""
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        original = batch.run()
        cache.select_generation(7)
        assert packed8_cache.uncacheable_upload(batch.selection, 7, 0, 3, 4, 16) is None
        batch.generation = 7
        promoted = batch.run()
        assert promoted.packed_probability_pairs_by_variant is original.packed_probability_pairs_by_variant
        assert packed8_cache.uncacheable_upload(batch.selection, 7, 0, 3, 4, 16) is None
        assert packed8_cache.uncacheable_upload(batch.selection, 7, 3, 3, 4, 16) is cache
        assert cache.hits == cache.misses == 1


def test_bounded_admission_preserves_first_batch_across_scans(batch: DecodeRequest) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES - 1) as cache:
        batch.run()
        assert cache.resident_bytes == 0
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        for _ in range(3):
            batch.metadata[0, 2] = 11
            batch.run()
            batch.metadata[0, 2] = 99
            batch.run()
            assert cache.resident_bytes == BATCH_BYTES
        assert cache.hits == 2
        assert cache.misses == 4
        assert batch.calls == [(False, False), (True, True), (False, False), (False, False), (False, False)]


@pytest.mark.parametrize(
    ("field", "invalid"),
    [("status", 1), ("dosage_sum", 510 * 5 + 1), ("dosage_square_sum", 510**2 * 5 + 1)],
)
def test_invalid_statistics_never_published(batch: DecodeRequest, field: str, invalid: int) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        previous = getattr(batch, field)
        setattr(batch, field, invalid)
        batch.run()
        setattr(batch, field, previous)
        batch.run()
        assert cache.hits == 0
        batch.run()
        assert cache.hits == 1
        assert cache.resident_bytes == BATCH_BYTES


def test_deleted_shared_array_revokes_reuse(batch: DecodeRequest) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        batch.run()
        batch.run().packed_probability_pairs_by_variant.delete()
        batch.run()
        assert cache.hits == 1
        assert cache.misses == 2


def test_pending_validation_never_waits_and_ready_entries_validate_once(
    batch: DecodeRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        with monkeypatch.context() as pending:
            pending.setattr(packed8_cache, "array_is_ready", lambda _: False)
            pending.setattr(packed8_cache, "valid_statistics", lambda _: pytest.fail("premature validation"))
            batch.run()
            batch.run()
            assert cache.hits == 0
        batch.run()
        monkeypatch.setattr(packed8_cache, "valid_statistics", lambda _: pytest.fail("duplicate validation"))
        batch.run()
        assert cache.hits == 2
        assert cache.misses == 2


def test_scopes_reset_on_exceptions_and_copied_contexts_release_entries(batch: DecodeRequest) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as outer:
        batch.run()
        with (
            pytest.raises(RuntimeError, match="abort"),
            packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as inner,
        ):
            batch.run()
            old_context = contextvars.copy_context()
            raise RuntimeError("abort")
        assert inner.resident_bytes == 0
        old_context.run(batch.run)
        batch.run()
        assert inner.resident_bytes == 0
        assert outer.hits == 1
        assert len(batch.calls) == 3


def test_backend_hit_skips_upload_and_decode(batch: DecodeRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = transport.BackendTransport()
    backend.retain_compressed_imputed_dosage_square_sum = False
    backend.collect_compressed_sparse_candidate_mask = False
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)

    def decode_uploaded(
        uploaded: transport.CompressedUpload,
        *,
        retain_imputed_dosage_square_sum: bool,
        collect_sparse_candidate_mask: bool,
    ) -> compressed_genotype.DecodedPacked8DeflateBatch:
        np.testing.assert_array_equal(jax.device_get(uploaded.slab), batch.slab)
        np.testing.assert_array_equal(jax.device_get(uploaded.metadata), batch.metadata)
        return batch.decode(
            retain_imputed_dosage_square_sum=retain_imputed_dosage_square_sum,
            collect_sparse_candidate_mask=collect_sparse_candidate_mask,
        )

    def transfer() -> transport.TransferredGenotypes:
        return backend.transfer_compressed_batch(
            group, batch.slab, batch.metadata, batch.compute_variant_count, None, 0
        )

    def unexpected_upload(*arguments: object, **options: object) -> None:
        pytest.fail("cache hit attempted a device_put")

    monkeypatch.setattr(transport.CompressedUpload, "decode", decode_uploaded)
    assert isinstance(transfer(), transport.CompressedUpload)
    assert not batch.calls
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        pending = transfer()
        assert isinstance(pending, transport.CompressedUpload)
        assert pending.reservation is not None
        changed = dataclasses.replace(pending.selection, selection_start=0)
        assert dataclasses.replace(pending, selection=changed).reservation is None
        assert dataclasses.replace(pending, slab=pending.slab.copy()).reservation is None
        assert cache.resident_bytes == BATCH_BYTES
        assert not batch.calls
        # The consumer runs outside the producer's context variables.
        first = contextvars.Context().run(backend.resolve_genotypes, pending)
        jax.block_until_ready(first.raw_packed8_statistics)
        backend.collect_compressed_sparse_candidate_mask = True
        monkeypatch.setattr(jax, "device_put", unexpected_upload)
        second = backend.resolve_genotypes(transfer())
        assert first.genotype_values is second.genotype_values
        assert first.sparse_candidate_mask is None
        assert second.sparse_candidate_mask is not None
        assert batch.calls == [(True, True)]
        assert cache.hits == 1


def test_verified_range_promotes_exact_bytes_and_reuses_across_modes(batch: DecodeRequest) -> None:
    """The index can mature after a first scan used up the entire budget."""
    backend = transport.BackendTransport()
    backend.retain_compressed_imputed_dosage_square_sum = True
    backend.collect_compressed_sparse_candidate_mask = False
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        first = batch.run()
        assert backend.reuse_compressed_batch(group, 17, 0, 3, 4, 16) is None
        batch.generation = 17
        expected = batch.run(square=True)
        assert expected.packed_probability_pairs_by_variant is first.packed_probability_pairs_by_variant
        assert expected.imputed_dosage_square_sum is not None
        expected.imputed_dosage_square_sum.delete()
        expected.genotype_mean.delete()
        quantitative = backend.reuse_compressed_batch(group, 17, 0, 3, 4, 16)
        assert quantitative is not None and quantitative.imputed_dosage_square_sum is not None
        assert quantitative.sparse_candidate_mask is None
        quantitative.genotype_mean.delete()
        backend.retain_compressed_imputed_dosage_square_sum = False
        backend.collect_compressed_sparse_candidate_mask = True
        firth = backend.reuse_compressed_batch(group, 17, 0, 3, 4, 16)
        assert firth is not None and firth.sparse_candidate_mask is not None
        assert firth.imputed_dosage_square_sum is None
        assert firth.genotype_values is first.packed_probability_pairs_by_variant
        assert cache.hits == 3 and cache.prepared_hits == 2 and cache.misses == 1
        assert cache.resident_bytes == BATCH_BYTES
    assert backend.reuse_compressed_batch(group, 17, 0, 3, 4, 16) is None
    assert cache.resident_bytes == 0


def test_verified_range_rejects_changed_input_or_geometry(batch: DecodeRequest) -> None:
    """Reusing a range requires every selection, range, layout and source field."""
    backend = transport.BackendTransport()
    backend.retain_compressed_imputed_dosage_square_sum = False
    backend.collect_compressed_sparse_candidate_mask = False
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    shifted = dataclasses.replace(
        group, compressed_transfer_selection=dataclasses.replace(batch.selection, selection_start=0)
    )
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        batch.run()
        batch.slab[9] ^= np.uint8(1)
        batch.generation = 5
        current = batch.run()
        assert cache.hits == 0 and cache.misses == 2
        assert backend.reuse_compressed_batch(group, 5, 1, 3, 4, 16) is None
        assert backend.reuse_compressed_batch(group, 5, 0, 2, 4, 16) is None
        assert backend.reuse_compressed_batch(group, 5, 0, 3, 5, 16) is None
        assert backend.reuse_compressed_batch(group, 5, 0, 3, 4, 32) is None
        assert backend.reuse_compressed_batch(shifted, 5, 0, 3, 4, 16) is None
        assert backend.reuse_compressed_batch(group, 5, 0, 3, 4, 16) is not None
        assert backend.reuse_compressed_batch(group, 6, 0, 3, 4, 16) is None
        assert cache.resident_bytes == 0
        batch.generation = 6
        replacement = batch.run()
        assert replacement.packed_probability_pairs_by_variant is not current.packed_probability_pairs_by_variant
        assert cache.resident_bytes == BATCH_BYTES
        batch.generation = None
        batch.run()
        assert cache.misses == 4 and cache.prepared_hits == 1
        assert backend.reuse_compressed_batch(group, 6, 0, 3, 4, 16) is None


def test_returning_to_previous_generation_cannot_resurrect_a_borrowed_batch(batch: DecodeRequest) -> None:
    """Keeping a borrowed batch alive must not preserve its retired native identity."""
    backend = tests.test_jax_backend.build_linear_backend()
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES):
        batch.generation = 5
        batch.run(square=True)
        borrowed = backend.reuse_compressed_batch(group, 5, 0, 3, 4, 16)
        assert borrowed is not None and borrowed.borrows_cached_moments
        batch.generation = 6
        batch.run(square=True)
        assert backend.reuse_compressed_batch(group, 6, 0, 3, 4, 16) is not None
        assert backend.reuse_compressed_batch(group, 5, 0, 3, 4, 16) is None
        assert not borrowed.genotype_mean.is_deleted()


def test_verified_range_requires_valid_and_live_arrays(batch: DecodeRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pending validation, error statuses and donated arrays cannot serve early lookups."""
    backend = transport.BackendTransport()
    backend.retain_compressed_imputed_dosage_square_sum = False
    backend.collect_compressed_sparse_candidate_mask = False
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    batch.generation = 3
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        batch.status = 1
        batch.run()
        assert backend.reuse_compressed_batch(group, 3, 0, 3, 4, 16) is None
        assert cache.resident_bytes == 0
        batch.status = 0
        batch.run()
        with monkeypatch.context() as pending:
            pending.setattr(packed8_cache, "array_is_ready", lambda _: False)
            assert backend.reuse_compressed_batch(group, 3, 0, 3, 4, 16) is None
        hit = backend.reuse_compressed_batch(group, 3, 0, 3, 4, 16)
        assert hit is not None
        hit.genotype_values.delete()
        assert backend.reuse_compressed_batch(group, 3, 0, 3, 4, 16) is None
        assert cache.resident_bytes == 0
        assert cache.prepared_hits == 1


def test_unrelated_byte_entries_cannot_starve_verified_source(batch: DecodeRequest) -> None:
    """Replacement during probation must leave room for the new file's first block."""
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        previous = batch.run()
        batch.metadata[0, 2] += 1
        batch.generation = 12
        accepted = batch.run()
        assert accepted.packed_probability_pairs_by_variant is not previous.packed_probability_pairs_by_variant
        assert batch.run().packed_probability_pairs_by_variant is accepted.packed_probability_pairs_by_variant
        assert cache.resident_bytes == BATCH_BYTES
        assert cache.misses == 2 and cache.hits == 1


def test_validation_exception_releases_budget(batch: DecodeRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed device read cannot consume space or supply a subsequent scan."""

    def fail_validation(statistics: contracts.DevicePacked8RawStatistics) -> bool:
        raise RuntimeError("transfer failed")

    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        batch.generation = 41
        first = batch.run()
        with monkeypatch.context() as pending:
            pending.setattr(packed8_cache, "valid_statistics", fail_validation)
            with pytest.raises(RuntimeError, match="transfer failed"):
                batch.run()
        assert cache.resident_bytes == 0
        assert batch.run().packed_probability_pairs_by_variant is not first.packed_probability_pairs_by_variant


def test_capacity_miss_leaves_upload_pending(batch: DecodeRequest) -> None:
    """An eligible range above the byte budget retains the ordinary asynchronous path."""
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    backend = transport.BackendTransport()
    backend.retain_compressed_imputed_dosage_square_sum = False
    backend.collect_compressed_sparse_candidate_mask = False
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES - 1) as cache:
        result = backend.transfer_compressed_batch(group, batch.slab, batch.metadata, batch.compute_variant_count, 2, 0)
        assert isinstance(result, transport.CompressedUpload)
        assert result.reservation is None
        assert cache.resident_bytes == 0 and cache.misses == 1


@pytest.mark.parametrize("next_generation", [1, 2])
def test_late_decode_cannot_replace_a_new_reservation(batch: DecodeRequest, next_generation: int) -> None:
    batch.generation = 1
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        pending = batch.prepare()
        assert isinstance(pending, packed8_cache.CacheEntry)
        assert cache.resident_bytes == BATCH_BYTES
        batch.start = 3
        assert batch.prepare() is None
        batch.start = 0
        batch.generation = next_generation
        retry = batch.run()
        pending.fill(batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True), None)
        hit = batch.run()
        assert hit.packed_probability_pairs_by_variant is retry.packed_probability_pairs_by_variant
        assert cache.resident_bytes == BATCH_BYTES
        assert cache.hits == 1 and cache.misses == 3


def test_incomplete_or_late_fill_does_not_publish(batch: DecodeRequest) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        pending = batch.prepare()
        assert isinstance(pending, packed8_cache.CacheEntry)
        pending.fill(batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=False), None)
        replacement = batch.prepare()
        assert isinstance(replacement, packed8_cache.CacheEntry)
        assert cache.hits == 0 and cache.misses == 2
    replacement.fill(batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True), None)
    assert cache.resident_bytes == 0


def test_new_backend_refunds_cancelled_transfer_for_another_range(batch: DecodeRequest) -> None:
    batch.generation = 1
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        assert isinstance(batch.prepare(), packed8_cache.CacheEntry)
        assert cache.resident_bytes == BATCH_BYTES
        transport.BackendTransport()
        assert cache.resident_bytes == 0
        batch.start = 5
        batch.run()
        transport.BackendTransport()
        batch.run()
        assert cache.resident_bytes == BATCH_BYTES and cache.hits == 1


def test_unready_verified_entry_preserves_both_budget_charges(
    batch: DecodeRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    with packed8_cache.resident_packed8(maximum_bytes=2 * BATCH_BYTES) as cache:
        first = batch.run()
        batch.generation = 1
        with monkeypatch.context() as pending:
            pending.setattr(packed8_cache, "array_is_ready", lambda _: False)
            verified = batch.run()
            pending.setattr(
                packed8_cache, "array_is_ready", lambda array: array is not verified.raw_packed8_statistics.statuses
            )
            batch.run()
            assert cache.resident_bytes == 2 * BATCH_BYTES
        assert batch.run().raw_packed8_statistics is verified.raw_packed8_statistics
        batch.generation = None
        assert batch.run().raw_packed8_statistics is first.raw_packed8_statistics
        batch.slab[1] += 1
        batch.run()
        assert cache.resident_bytes == BATCH_BYTES


def test_full_block_validation_survives_promotion_but_not_array_deletion(
    batch: DecodeRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an exact, live payload can skip first-reuse validation."""
    batch.compute_variant_count = len(batch.metadata)
    backend = transport.BackendTransport()
    backend.retain_compressed_imputed_dosage_square_sum = False
    backend.collect_compressed_sparse_candidate_mask = False
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        pending = batch.prepare()
        assert isinstance(pending, packed8_cache.CacheEntry)
        full = jax.block_until_ready(
            batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True)
        )
        pending.fill(full, backend.packed8_validation)
        backend.packed8_validation.complete = True
        monkeypatch.setattr(packed8_cache, "valid_statistics", lambda _: pytest.fail("already validated"))
        monkeypatch.setattr(packed8_cache, "array_is_ready", lambda _: pytest.fail("already materialized"))
        batch.generation = 9
        assert batch.run().raw_packed8_statistics is full.raw_packed8_statistics
        assert backend.reuse_compressed_batch(group, 9, 0, 3, 3, 16) is not None
        full.raw_packed8_statistics.statuses.delete()
        assert backend.reuse_compressed_batch(group, 9, 0, 3, 3, 16) is None
        assert cache.resident_bytes == 0


def test_local_check_after_failure_cannot_confirm_other_entries(batch: DecodeRequest) -> None:
    """An interrupted run can contain both successful and unprocessed full blocks."""
    batch.generation = 7
    batch.compute_variant_count = len(batch.metadata)
    with packed8_cache.resident_packed8(maximum_bytes=2 * BATCH_BYTES) as cache:
        interrupted = transport.BackendTransport()
        for offset in (0, 3):
            batch.start = offset
            batch.status = offset
            pending = batch.prepare()
            assert isinstance(pending, packed8_cache.CacheEntry)
            decoded = batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True)
            pending.fill(jax.block_until_ready(decoded), interrupted.packed8_validation)
        # A different backend finishing successfully cannot confirm this run.
        transport.BackendTransport().packed8_validation.complete = True
        batch.start = 0
        batch.status = 0
        batch.run()
        assert cache.hits == 1
        assert not interrupted.packed8_validation.complete
        batch.start = 3
        retry = batch.run()
        assert cache.hits == 1 and cache.misses == 3
        np.testing.assert_array_equal(retry.raw_packed8_statistics.statuses, [0, 0, 0])


def test_successful_run_still_checks_unmaterialized_padding(
    batch: DecodeRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An invalid status only in the last padded slot must still prevent a hit."""
    backend = transport.BackendTransport()
    backend.retain_compressed_imputed_dosage_square_sum = False
    backend.collect_compressed_sparse_candidate_mask = False
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    full = batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True)
    statistics = dataclasses.replace(
        full.raw_packed8_statistics, statuses=jax.device_put(np.array([0, 0, 0, 1], np.uint32))
    )
    invalid = dataclasses.replace(full, raw_packed8_statistics=statistics)
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        with monkeypatch.context() as decoder:
            decoder.setattr(transport.CompressedUpload, "decode", lambda *_args, **_kwargs: invalid)
            pending = backend.transfer_compressed_batch(group, batch.slab, batch.metadata, 4, 1, 0)
            backend.resolve_genotypes(pending)
        jax.block_until_ready(statistics)
        backend.packed8_validation.complete = True
        assert backend.reuse_compressed_batch(group, 1, 0, 3, 4, 16) is None
        assert cache.resident_bytes == 0 and cache.hits == 0


@pytest.mark.parametrize(
    ("width", "complete", "published"),
    [(3, True, True), (3, False, True), (3, True, False), (4, True, True)],
)
def test_only_full_verified_hits_can_reuse_native_columns(
    batch: DecodeRequest, monkeypatch: pytest.MonkeyPatch, width: int, *, complete: bool, published: bool
) -> None:
    """The first read and any locally revalidated hit must still deliver raw statistics."""
    batch.compute_variant_count = width
    backend = tests.test_jax_backend.build_linear_backend()
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    full = jax.block_until_ready(
        batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True)
    )
    monkeypatch.setattr(transport.CompressedUpload, "decode", lambda *_args, **_kwargs: full)
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES):
        upload = backend.transfer_compressed_batch(group, batch.slab, batch.metadata, width, 9, 0)
        assert isinstance(upload, transport.CompressedUpload) and upload.reservation is not None
        assert upload.reservation.output_columns is None
        columns = object() if published else None
        upload.reservation.output_columns = columns
        first = backend.resolve_genotypes(upload)
        assert first.output_columns is None and first.raw_packed8_statistics is full.raw_packed8_statistics
        assert not first.borrows_cached_moments
        assert first.genotype_mean is not full.genotype_mean
        assert first.imputed_dosage_square_sum is not full.imputed_dosage_square_sum
        backend.packed8_validation.complete = complete
        for _ in range(2):
            hit = backend.reuse_compressed_batch(group, 9, 0, 3, width, batch.slab.size)
            assert hit is not None and hit.genotype_values is first.genotype_values
            assert hit.borrows_cached_moments and hit.sparse_candidate_mask is None
            assert hit.genotype_mean is full.genotype_mean
            assert hit.imputed_dosage_square_sum is not None
            assert hit.imputed_dosage_square_sum is full.imputed_dosage_square_sum
            if width == 3 and complete and published:
                assert hit.output_columns is columns and hit.raw_packed8_statistics is None
            else:
                assert hit.output_columns is None and hit.raw_packed8_statistics is full.raw_packed8_statistics
                assert upload.reservation.output_columns is None


@pytest.mark.parametrize("width", [3, 4])
def test_repeated_linear_scores_preserve_cached_moments(batch: DecodeRequest, width: int) -> None:
    """Repeated full and padded scores must agree with donation of private copies."""
    backend = tests.test_jax_backend.build_linear_backend()
    group = backend.prepare_group(
        phenotype_matrix=np.asarray([[0, 2, 1, 4, 3]], dtype=np.float64),
        covariate_matrix=np.ones((5, 1), dtype=np.float64),
        source_sample_count=batch.selection.source_sample_count,
        selected_sample_count=batch.selection.selected_sample_count,
        selection_start=batch.selection.selection_start,
        selected_sample_indices=None,
    )
    chromosome = backend.prepare_chromosome(group, np.zeros((1, 5), dtype=np.float64))
    batch.generation = 5
    batch.compute_variant_count = width
    batch.dosage_sum = 5 * 255
    batch.dosage_square_sum = 9 * 255**2
    dosages = np.tile(np.asarray([0, 0, 1, 2, 2], dtype=np.float64), (width, 1))
    packed = tests.test_regenie2_binary_pipeline.encode_integer_dosages_as_packed8(dosages)
    decoded = dataclasses.replace(
        batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True),
        packed_probability_pairs_by_variant=jax.device_put(packed),
        imputed_dosage_square_sum=jax.device_put(np.full(width, 9, dtype=np.float64)),
    )
    assert decoded.imputed_dosage_square_sum is not None
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES):
        entry = batch.prepare()
        assert entry is not None
        entry.fill(jax.block_until_ready(decoded), backend.packed8_validation)
        backend.packed8_validation.complete = True
        private = transport.device_genotype_batch_from_decoded(batch.run(square=True), reservation=None)
        assert not private.borrows_cached_moments
        assert private.genotype_mean is not decoded.genotype_mean
        assert private.imputed_dosage_square_sum is not decoded.imputed_dosage_square_sum
        expected = jax.device_get(backend.compute_batch(chromosome, private).association)
        assert np.all(np.isfinite(expected.beta))
        for _ in range(2):
            hit = backend.reuse_compressed_batch(group, 5, 0, 3, width, batch.slab.size)
            assert hit is not None and hit.borrows_cached_moments
            observed = jax.device_get(backend.compute_batch(chromosome, hit).association)
            for actual, reference in zip(jax.tree.leaves(observed), jax.tree.leaves(expected), strict=True):
                np.testing.assert_array_equal(actual, reference)
            assert not decoded.genotype_mean.is_deleted()
            assert not decoded.imputed_dosage_square_sum.is_deleted()


def test_quantitative_cache_preserves_low_bits_across_binary_reads(batch: DecodeRequest) -> None:
    """A binary read may narrow its private mean without modifying cached quantitative moments."""
    batch.generation = 27
    backend = tests.test_jax_backend.build_linear_backend()
    binary = tests.test_jax_backend.build_binary_score_backend()
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    means = np.full(4, 1.0 + 2.0**-29, dtype=np.float64)
    squares = np.full(4, 7.0 + 2.0**-26, dtype=np.float64)
    decoded = dataclasses.replace(
        batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True),
        genotype_mean=jax.device_put(means),
        imputed_dosage_square_sum=jax.device_put(squares),
    )
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES) as cache:
        entry = batch.prepare()
        assert entry is not None
        entry.fill(jax.block_until_ready(decoded), backend.packed8_validation)
        backend.packed8_validation.complete = True
        narrow = binary.reuse_compressed_batch(group, 27, 0, 3, 4, batch.slab.size)
        assert narrow is not None
        np.testing.assert_array_equal(narrow.genotype_mean, means.astype(np.float32), strict=True)
        narrow.genotype_mean.delete()
        wide = backend.reuse_compressed_batch(group, 27, 0, 3, 4, batch.slab.size)
        assert wide is not None and wide.borrows_cached_moments
        assert wide.imputed_dosage_square_sum is not None
        np.testing.assert_array_equal(wide.genotype_mean, means, strict=True)
        np.testing.assert_array_equal(wide.imputed_dosage_square_sum, squares, strict=True)
        assert cache.resident_bytes == sum(array.nbytes for array in jax.tree.leaves(decoded))


def test_binary_hits_can_donate_private_means_after_linear_reuse(batch: DecodeRequest) -> None:
    """Binary scores and Firth must keep their private mean even after a linear hit."""
    linear = tests.test_jax_backend.build_linear_backend()
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES):
        batch.generation = 5
        batch.run(square=True)
        borrowed = linear.reuse_compressed_batch(group, 5, 0, 3, 4, 16)
        assert borrowed is not None and borrowed.borrows_cached_moments
        for backend in (
            tests.test_jax_backend.build_binary_score_backend(),
            tests.test_jax_backend.build_firth_backend(),
        ):
            binary = backend.reuse_compressed_batch(group, 5, 0, 3, 4, 16)
            assert binary is not None and not binary.borrows_cached_moments
            assert binary.genotype_mean is not borrowed.genotype_mean
            assert binary.genotype_mean.dtype == np.float32
            assert borrowed.genotype_mean.dtype == np.float64
            assert binary.imputed_dosage_square_sum is None
            assert (binary.sparse_candidate_mask is not None) == backend.collect_compressed_sparse_candidate_mask
            binary.genotype_mean.delete()
            assert not borrowed.genotype_mean.is_deleted()
        assert linear.reuse_compressed_batch(group, 5, 0, 3, 4, 16) is not None


@pytest.mark.parametrize("success", [True, False])
def test_verified_promotion_requires_its_own_success_flag(batch: DecodeRequest, *, success: bool) -> None:
    """A byte hit may publish Arrow columns only for the newly verified source."""
    backend = transport.BackendTransport()
    backend.retain_compressed_imputed_dosage_square_sum = True
    backend.collect_compressed_sparse_candidate_mask = False
    group = contracts.DeviceGroupState(association_state=object(), compressed_transfer_selection=batch.selection)
    batch.compute_variant_count = len(batch.metadata)
    with packed8_cache.resident_packed8(maximum_bytes=BATCH_BYTES):
        original = batch.run()
        assert packed8_cache.resident_scan() is None
        promoted = backend.transfer_compressed_batch(group, batch.slab, batch.metadata, 3, 17, 0)
        assert isinstance(promoted, contracts.DeviceGenotypeBatch)
        assert promoted.raw_packed8_statistics is original.raw_packed8_statistics
        assert promoted.reservation is not None and promoted.reservation.validation is backend.packed8_validation
        columns = object()
        promoted.reservation.output_columns = columns
        assert packed8_cache.resident_scan() is None
        backend.packed8_validation.complete = success
        assert (packed8_cache.resident_scan() is not None) == success
        hit = backend.reuse_compressed_batch(group, 17, 0, 3, 3, 16)
        assert hit is not None
        if success:
            assert hit.output_columns is columns and hit.raw_packed8_statistics is None
        else:
            assert hit.output_columns is None and hit.raw_packed8_statistics is original.raw_packed8_statistics
    assert packed8_cache.resident_scan() is None


def test_resident_hint_requires_contiguous_confirmed_blocks_and_keeps_padding_checks(batch: DecodeRequest) -> None:
    """A completed tail contributes to the planning hint even before its first local validation."""
    batch.generation = 7
    validation = packed8_cache.StatisticsValidation(complete=False)
    with packed8_cache.resident_packed8(maximum_bytes=3 * BATCH_BYTES):
        for start in (0, 3, 8):
            batch.start = start
            entry = batch.prepare()
            assert entry is not None
            assert packed8_cache.resident_scan() is None
            entry.fill(
                batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True), validation
            )
            if start == 0:
                assert packed8_cache.resident_scan() is None
                validation.complete = True
            scan = packed8_cache.resident_scan()
            if start == 8:
                assert scan is None
            else:
                assert scan is not None and scan.chunk_stops[-1] == start + 3
                assert scan.selection_start == 1 and scan.sample_count == 5 and scan.generation == 7
                assert entry.needs_padding_check
