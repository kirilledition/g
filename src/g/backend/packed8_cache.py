"""Opt-in, scope-bound reuse of decoded packed8 batches across sequential GPU scans."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import typing
from dataclasses import dataclass

import jax
import numpy as np

if typing.TYPE_CHECKING:
    import collections.abc

    import numpy.typing as npt

    from g.backend import contracts
    from g.compute.common import compressed_genotype


@dataclass(frozen=True, slots=True)
class _VerifiedRange:
    generation: int
    variant_start: int


@dataclass(frozen=True, slots=True)
class _BatchKey:
    device: jax.Device
    source_sample_count: int
    selected_sample_count: int
    selection_start: int
    compute_variant_count: int
    slab_size: int
    logical_variant_count: int
    identity: bytes | _VerifiedRange

    @property
    def size(self) -> int:
        """Count both probabilities, two binary64 moments, the mask, two totals and one status."""
        return self.compute_variant_count * (2 * self.selected_sample_count + 16 + 1 + 16 + 4)


@dataclass(frozen=True, slots=True)
class SourceKey:
    """Verified block identity before any phenotype-specific sample selection."""

    identity: _VerifiedRange
    device: jax.Device
    source_sample_count: int
    compute_variant_count: int
    logical_variant_count: int
    slab_size: int

    @property
    def size(self) -> int:
        """Return two probability bytes per sample and one uint32 status per row."""
        return self.compute_variant_count * (2 * self.source_sample_count + 4)


@dataclass(slots=True)
class _SourceEntry:
    source: contracts.DeviceSharedSourceBatch
    validated: bool


@dataclass(slots=True)
class StatisticsValidation:
    """Record completion of all row checks without holding any device buffers."""

    complete: bool


@dataclass(slots=True)
class CacheEntry:
    """Reserve bytes on the producer before the compute worker submits decoding.

    Only the producer touches the cache maps and budget. The consumer publishes
    one complete batch through this object, even outside the producer context.
    A late fill of a revoked reservation cannot replace a newer entry.
    """

    prefix: bytes | None
    size: int
    device: jax.Device
    selected_sample_count: int
    decoded: compressed_genotype.DecodedPacked8DeflateBatch | None
    validation: StatisticsValidation | None
    output_columns: object | None
    needs_padding_check: bool

    def fill(
        self, decoded: compressed_genotype.DecodedPacked8DeflateBatch, validation: StatisticsValidation | None
    ) -> None:
        """Retain only complete device batches matching the reserved payload."""
        arrays = jax.tree.leaves(decoded)
        if (
            self.decoded is None
            and sum(array.nbytes for array in arrays) == self.size
            and decoded.genotype_mean.dtype == np.float64
            and decoded.imputed_dosage_square_sum is not None
            and decoded.imputed_dosage_square_sum.dtype == np.float64
            and decoded.sparse_candidate_mask is not None
            and decoded.raw_packed8_statistics.selected_sample_count == self.selected_sample_count
            and all(array.device == self.device for array in arrays)
        ):
            self.validation = validation
            self.decoded = decoded


class Packed8Cache:
    """First-fit cache for repeated scans whose working set may exceed the budget.

    Retaining the first batches prevents a sequential scan larger than the cache
    from evicting every useful entry before the next scan reaches it.

    Attributes:
        hits: Number of validated reuses.
        misses: Number of eligible batches requiring decoding.
        prepared_hits: Subset of hits served before Rust packs a block.
        share_firth_sources: Set before a sequential multi-mask Firth analysis
            to retain full source blocks instead of per-selection batches.
        source_fills: Full source blocks retained for sequential Firth groups.
        source_hits: Reuses of verified source blocks before packing.

    """

    def __init__(self, maximum_bytes: int) -> None:
        """Reserve a budget for the decoded arrays, without preallocating memory."""
        self._remaining_bytes = maximum_bytes
        self._prepared: dict[_BatchKey, CacheEntry] = {}
        self._unverified: dict[_BatchKey, CacheEntry] = {}
        self._sources: dict[SourceKey, _SourceEntry] = {}
        self.share_firth_sources = False
        self.source_fills = 0
        self.source_hits = 0
        self._generation: int | None = None
        self.prepared_hits = 0
        self.hits = 0
        self.misses = 0
        self._closed = False

    @property
    def resident_bytes(self) -> int:
        """Return bytes charged for decoded payloads, including pending reservations."""
        selected = sum(batch.size for entries in (self._prepared, self._unverified) for batch in entries.values())
        return selected + sum(key.size for key in self._sources)

    def close(self) -> None:
        """Release all references and disable stale copies of the context."""
        self._closed = True
        self._prepared.clear()
        self._unverified.clear()
        self._sources.clear()
        self._remaining_bytes = 0

    def select_generation(self, generation: int | None) -> None:
        """Retire native identities when the reader changes or returns to probation."""
        if self._generation == generation:
            return
        self._remaining_bytes += sum(batch.size for batch in self._prepared.values())
        self._remaining_bytes += sum(key.size for key in self._sources)
        self._prepared.clear()
        self._sources.clear()
        self._generation = generation

    def source_key(
        self,
        selection: contracts.DeviceCompressedTransferSelection,
        generation: int | None,
        variant_start: int,
        logical_variant_count: int,
        compute_variant_count: int,
        slab_size: int,
    ) -> SourceKey | None:
        """Require a verified native range and a valid selection on the source GPU."""
        self.select_generation(generation)
        indices = selection.selected_sample_indices
        start = selection.selection_start
        count = selection.selected_sample_count
        if (
            generation is None
            or generation <= 0
            or variant_start < 0
            or not 0 < logical_variant_count <= compute_variant_count
            or slab_size <= 0
            or not 0 < count <= selection.source_sample_count
            or not -1 <= start <= selection.source_sample_count - count
            or indices.shape != ((count,) if start == -1 else (0,))
            or indices.dtype != np.uint32
            or indices.is_deleted()
            or not jax.config.x64_enabled
        ):
            return None
        device = single_gpu_device(indices)
        if device is None:
            return None
        return SourceKey(
            _VerifiedRange(generation, variant_start),
            device,
            selection.source_sample_count,
            compute_variant_count,
            logical_variant_count,
            slab_size,
        )

    def can_retain_source(self, key: SourceKey) -> bool:
        """Apply the existing shared-source limit and the common byte budget."""
        return (
            not self._closed
            and key.identity.generation == self._generation
            and key not in self._sources
            and key.size <= min(128 * 1024**2, self._remaining_bytes)
        )

    def retain_source(self, key: SourceKey, source: contracts.DeviceSharedSourceBatch) -> None:
        """Retain only source pairs and status bits, never a group's statistics."""
        pairs = source.packed_probability_pairs_by_variant
        statuses = source.statuses
        if (
            self.can_retain_source(key)
            and source.logical_variant_count == key.logical_variant_count
            and pairs.shape == (key.compute_variant_count, key.source_sample_count, 2)
            and pairs.dtype == np.uint8
            and statuses.shape == (key.compute_variant_count,)
            and statuses.dtype == np.uint32
            and pairs.device == statuses.device == key.device
        ):
            self._sources[key] = _SourceEntry(source, validated=False)
            self._remaining_bytes -= key.size
            self.source_fills += 1

    def lookup_source(self, key: SourceKey) -> contracts.DeviceSharedSourceBatch | None:
        """Validate the full source once before reselecting an independent sample group."""
        entry = self._sources.get(key)
        if entry is None:
            return None
        source = entry.source
        try:
            if not source.packed_probability_pairs_by_variant.is_deleted() and not source.statuses.is_deleted():
                if not entry.validated:
                    if not array_is_ready(source.statuses):
                        return None
                    if np.any(jax.device_get(source.statuses)):
                        raise ValueError("An invalid packed8 source cannot be reused.")
                    entry.validated = True
                self.source_hits += 1
                return source
        except Exception:
            del self._sources[key]
            self._remaining_bytes += key.size
            raise
        del self._sources[key]
        self._remaining_bytes += key.size
        return None

    def lookup(
        self,
        key: _BatchKey,
        slab: npt.NDArray[np.uint8] | None,
    ) -> CacheEntry | None:
        """Check source identity or exact bytes and admit only successfully decoded data."""
        entries = self._prepared if isinstance(key.identity, _VerifiedRange) else self._unverified
        batch = entries.get(key)
        if batch is None:
            return None

        # The metadata includes checksums but cannot prove payload equality.
        # bytes.startswith compares a contiguous buffer without copying it.
        if batch.prefix is None:
            matches = isinstance(key.identity, _VerifiedRange)
        else:
            matches = slab is not None and batch.prefix.startswith(memoryview(slab)[: len(batch.prefix)])
        # A cancelled transfer may never publish its payload. Reclaim its
        # reservation on the next lookup without waiting for the worker.
        decoded = batch.decoded
        try:
            if matches and decoded is not None and not any(array.is_deleted() for array in jax.tree.leaves(decoded)):
                if batch.validation is not None and batch.validation.complete and not batch.needs_padding_check:
                    return batch
                # A local device check cannot publish native columns from an
                # interrupted writer, even if the statistics themselves are valid.
                batch.output_columns = None
                statistics = decoded.raw_packed8_statistics
                if not all(array_is_ready(array) for array in jax.tree.leaves(statistics)):
                    return None
                if valid_statistics(statistics):
                    # Local validation covers only this entry. Never acknowledge
                    # other blocks from an incomplete native run.
                    batch.validation = StatisticsValidation(complete=True)
                    batch.needs_padding_check = False
                    return batch
        except Exception:
            # A failed device query must not leave the entry eligible again.
            del entries[key]
            self._remaining_bytes += batch.size
            raise

        del entries[key]
        self._remaining_bytes += batch.size
        return None

    def record_miss(self) -> None:
        """Count a miss once the producer has chosen its transfer route."""
        self.misses += 1

    def reserve_or_reuse(
        self,
        key: _BatchKey,
        slab: npt.NDArray[np.uint8],
        metadata: npt.NDArray[np.uint32],
    ) -> CacheEntry | None:
        """Return a hit, reserve a pending entry, or fall back to ordinary delivery."""
        batch = self.lookup(key, slab)
        verified = isinstance(key.identity, _VerifiedRange)
        if batch is None and verified and key not in self._prepared and self._unverified:
            # A first scan may precede publication of the immutable native
            # index. Promote its byte-checked entry without charging it twice.
            previous = dataclasses.replace(key, identity=metadata.tobytes())
            batch = self.lookup(previous, slab)
            if batch is not None:
                batch = dataclasses.replace(self._unverified.pop(previous), prefix=None, output_columns=None)
                self._prepared[key] = batch
        if batch is not None:
            self.hits += 1
            return batch

        self.record_miss()
        expected_bytes = key.size
        entries = self._prepared if verified else self._unverified
        if key in entries:
            return None
        # A different file can fill the entire budget during probation.
        # Prefer its verified successor over unmatched byte-keyed entries.
        if verified and self._unverified and expected_bytes > self._remaining_bytes:
            self._remaining_bytes += sum(batch.size for batch in self._unverified.values())
            self._unverified.clear()
        if expected_bytes > self._remaining_bytes:
            return None

        # Schedule rows are in physical order and may end with unused slots.
        # Widen before addition so corrupt offsets cannot wrap into the slab.
        ends = np.add(metadata[:, 0], metadata[:, 1], dtype=np.uint64)
        stop = int(np.max(ends))
        if not 0 < stop <= key.slab_size:
            return None
        reservation = CacheEntry(
            prefix=None if verified else slab[:stop].tobytes(),
            size=expected_bytes,
            device=key.device,
            selected_sample_count=key.selected_sample_count,
            decoded=None,
            validation=None,
            output_columns=None,
            needs_padding_check=key.logical_variant_count < key.compute_variant_count,
        )
        self._remaining_bytes -= expected_bytes
        entries[key] = reservation
        return reservation


_active: contextvars.ContextVar[Packed8Cache | None] = contextvars.ContextVar("resident_packed8", default=None)


def firth_source_cache() -> Packed8Cache | None:
    """Return a live producer cache explicitly configured for multi-mask Firth."""
    cache = _active.get()
    return cache if cache is not None and not cache._closed and cache.share_firth_sources else None


def discard_unfinished_transfers() -> None:
    """Refund reservations after cancellation, once a new sequential scan starts."""
    cache = _active.get()
    if cache is not None and not cache._closed:
        for entries in (cache._prepared, cache._unverified):
            for key in [key for key, entry in entries.items() if entry.decoded is None]:
                cache._remaining_bytes += entries.pop(key).size


def cache_active() -> bool:
    """Return whether the current producer has opted into a live cache."""
    cache = _active.get()
    return cache is not None and not cache._closed


@contextlib.contextmanager
def resident_packed8(*, maximum_bytes: int) -> collections.abc.Generator[Packed8Cache]:
    """Share decoded batches across sequential analyses in the current context.

    Args:
        maximum_bytes: Positive byte limit for retained GPU array payloads.
            Keep separate headroom for JAX working memory, the output pipeline
            and allocator overhead. Before native index admission, exact compressed
            prefixes remain on the host.

    Yields:
        Cache counters. Exiting the context releases its references, including
        on exceptions. Run analyses sequentially without sharing this context
        with concurrent producers.

    Raises:
        ValueError: If the byte limit is not a positive integer.

    """
    if type(maximum_bytes) is not int or maximum_bytes <= 0:
        raise ValueError("Packed8 cache maximum_bytes must be a positive integer.")
    cache = Packed8Cache(maximum_bytes)
    token = _active.set(cache)
    try:
        yield cache
    finally:
        _active.reset(token)
        cache.close()


def single_gpu_device(indices: jax.Array) -> jax.Device | None:
    """Resolve the single GPU already selected by the transfer producer."""
    device = indices.device
    return device if isinstance(device, jax.Device) and device.platform == "gpu" else None


def array_is_ready(array: jax.Array) -> bool:
    """Skip unresolved arrays without introducing a per-batch device wait."""
    # Some JAX backends do not provide the nonblocking readiness query.
    ready: collections.abc.Callable[[], bool] | None = getattr(array, "is_ready", None)
    return ready is not None and ready()


def valid_statistics(statistics: contracts.DevicePacked8RawStatistics) -> bool:
    """Check the same per-row status bits and diploid bounds as Rust output validation."""
    # A padded tail or an incomplete run may still need a host copy.
    host = typing.cast("contracts.HostPacked8RawStatistics", jax.device_get(statistics))
    maximum_dosage = 2 * 255
    return (
        not np.any(host.statuses)
        and not np.any(host.dosage_sums > maximum_dosage * host.selected_sample_count)
        and not np.any(host.dosage_square_sums > maximum_dosage**2 * host.selected_sample_count)
    )


def batch_key(
    selection: contracts.DeviceCompressedTransferSelection,
    compute_variant_count: int,
    logical_variant_count: int,
    slab_size: int,
    identity: bytes | _VerifiedRange,
) -> _BatchKey | None:
    """Qualify contiguous single-device inputs and preserve every decoder parameter."""
    indices = selection.selected_sample_indices
    if (
        selection.selection_start < 0
        or not 0 < selection.selected_sample_count <= selection.source_sample_count - selection.selection_start
        or indices.shape != (0,)
        or indices.dtype != np.uint32
        or indices.is_deleted()
        or not 0 < logical_variant_count <= compute_variant_count
        or slab_size <= 0
        or not jax.config.x64_enabled
    ):
        return None
    device = single_gpu_device(indices)
    if device is None:
        return None
    return _BatchKey(
        device=device,
        source_sample_count=selection.source_sample_count,
        selected_sample_count=selection.selected_sample_count,
        selection_start=selection.selection_start,
        compute_variant_count=compute_variant_count,
        slab_size=slab_size,
        logical_variant_count=logical_variant_count,
        identity=identity,
    )


def uncacheable_upload(
    selection: contracts.DeviceCompressedTransferSelection | None,
    generation: int,
    variant_start: int,
    logical_variant_count: int,
    compute_variant_count: int,
    slab_size: int,
) -> Packed8Cache | None:
    """Allow a native transfer only when neither reuse nor reservation is possible."""
    cache = _active.get()
    if (
        selection is None
        or cache is None
        or cache._closed
        or cache.share_firth_sources
        or cache._generation != generation
        or cache._unverified
    ):
        return None
    key = batch_key(
        selection, compute_variant_count, logical_variant_count, slab_size, _VerifiedRange(generation, variant_start)
    )
    if key is None or key in cache._prepared or key.size <= cache._remaining_bytes:
        return None
    return cache


def reuse_verified_batch(
    *,
    index_generation: int,
    variant_start: int,
    logical_variant_count: int,
    compute_variant_count: int,
    slab_size: int,
    transfer_selection: contracts.DeviceCompressedTransferSelection,
) -> CacheEntry | None:
    """Look up a previously decoded block before reading the compressed source."""
    cache = _active.get()
    if cache is None or cache._closed:
        return None
    cache.select_generation(index_generation)
    key = batch_key(
        transfer_selection,
        compute_variant_count,
        logical_variant_count,
        slab_size,
        _VerifiedRange(index_generation, variant_start),
    )
    if key is None:
        return None
    batch = cache.lookup(key, None)
    if batch is None:
        return None
    cache.hits += 1
    cache.prepared_hits += 1
    return batch


def valid_compressed_input(slab: npt.NDArray[np.uint8], metadata: npt.NDArray[np.uint32]) -> bool:
    """Require contiguous compressed bytes and a supported physical row schedule."""
    return (
        slab.ndim == 1
        and slab.dtype == np.uint8
        and slab.flags.c_contiguous
        and metadata.ndim == 2
        and metadata.shape[1] in (3, 4)
        and metadata.dtype == np.uint32
        and metadata.flags.c_contiguous
    )


def prepare_cached_batch(
    *,
    index_generation: int | None,
    variant_start: int,
    compressed_slab: npt.NDArray[np.uint8],
    compressed_metadata: npt.NDArray[np.uint32],
    transfer_selection: contracts.DeviceCompressedTransferSelection,
    compute_variant_count: int,
) -> CacheEntry | None:
    """Check for reuse or reserve an entry before scheduling an upload."""
    cache = _active.get()
    if cache is not None and not cache._closed and valid_compressed_input(compressed_slab, compressed_metadata):
        cache.select_generation(index_generation)
        identity = (
            compressed_metadata.tobytes()
            if index_generation is None
            else _VerifiedRange(index_generation, variant_start)
        )
        key = batch_key(
            transfer_selection, compute_variant_count, compressed_metadata.shape[0], compressed_slab.size, identity
        )
        if key is not None:
            return cache.reserve_or_reuse(key, compressed_slab, compressed_metadata)
    return None


def select_operands(
    decoded: compressed_genotype.DecodedPacked8DeflateBatch,
    *,
    retain_imputed_dosage_square_sum: bool,
    collect_sparse_candidate_mask: bool,
) -> compressed_genotype.DecodedPacked8DeflateBatch:
    """Make private copies of donated moments and select the requested mask."""
    # Linear and binary kernels donate the moments. The large probability
    # buffer, raw integer summaries and sparse mask are read-only operands.
    square_sum = decoded.imputed_dosage_square_sum
    return dataclasses.replace(
        decoded,
        genotype_mean=(
            decoded.genotype_mean.copy()
            if retain_imputed_dosage_square_sum
            else decoded.genotype_mean.astype(np.float32)
        ),
        imputed_dosage_square_sum=square_sum.copy()
        if retain_imputed_dosage_square_sum and square_sum is not None
        else None,
        sparse_candidate_mask=decoded.sparse_candidate_mask if collect_sparse_candidate_mask else None,
    )


@dataclass(frozen=True, slots=True)
class _ResidentScan:
    generation: int
    selection_start: int
    sample_count: int
    chunk_size: int
    chunk_stops: list[int]


def resident_scan() -> _ResidentScan | None:
    """Describe contiguous confirmed coverage for scheduling, without touching the GPU.

    The native reader matches generation, selection and every planned range.
    Actual reuse still goes through the full per-batch checks.
    """
    cache = _active.get()
    if cache is None or cache._closed or cache._generation is None or not cache._prepared:
        return None
    first = next(iter(cache._prepared))
    stops: list[int] = []
    for key, entry in cache._prepared.items():
        if (
            entry.decoded is None
            or entry.validation is None
            or not entry.validation.complete
            or not isinstance(key.identity, _VerifiedRange)
            or key.identity.generation != cache._generation
            or key.identity.variant_start != (stops[-1] if stops else 0)
            or key.device != first.device
            or key.selection_start != first.selection_start
            or key.selected_sample_count != first.selected_sample_count
            or key.compute_variant_count != first.compute_variant_count
        ):
            return None
        stops.append(key.identity.variant_start + key.logical_variant_count)
    return _ResidentScan(
        generation=cache._generation,
        selection_start=first.selection_start,
        sample_count=first.selected_sample_count,
        chunk_size=first.compute_variant_count,
        chunk_stops=stops,
    )
