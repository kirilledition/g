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


class _Decoder(typing.Protocol):
    def __call__(
        self,
        *,
        retain_imputed_dosage_square_sum: bool,
        collect_sparse_candidate_mask: bool,
    ) -> compressed_genotype.DecodedPacked8DeflateBatch: ...


@dataclass(frozen=True, slots=True)
class _BatchKey:
    device: jax.Device
    source_sample_count: int
    selected_sample_count: int
    selection_start: int
    compute_variant_count: int
    slab_size: int
    metadata_columns: int
    metadata: bytes


@dataclass(frozen=True, slots=True)
class _ResidentBatch:
    prefix: bytes
    decoded: compressed_genotype.DecodedPacked8DeflateBatch
    size: int
    validated: bool


class Packed8Cache:
    """First-fit cache for repeated scans whose working set may exceed the budget.

    Retaining the first batches prevents a sequential scan larger than the cache
    from evicting every useful entry before the next scan reaches it.

    Attributes:
        hits: Number of validated reuses.
        misses: Number of eligible batches requiring decoding.

    """

    def __init__(self, maximum_bytes: int) -> None:
        """Reserve a budget for the decoded arrays, without preallocating memory."""
        self._remaining_bytes = maximum_bytes
        self._batches: dict[_BatchKey, _ResidentBatch] = {}
        self.hits = 0
        self.misses = 0
        self._closed = False

    @property
    def resident_bytes(self) -> int:
        """Return decoded array payload bytes, including entries pending validation."""
        return sum(batch.size for batch in self._batches.values())

    def close(self) -> None:
        """Release all references and disable stale copies of the context."""
        self._closed = True
        self._batches.clear()
        self._remaining_bytes = 0

    def lookup(
        self,
        key: _BatchKey,
        slab: npt.NDArray[np.uint8],
    ) -> compressed_genotype.DecodedPacked8DeflateBatch | None:
        """Check exact payload equality and admit only successfully decoded data."""
        batch = self._batches.get(key)
        if batch is None:
            return None

        # The metadata includes checksums but cannot prove payload equality.
        # bytes.startswith compares a contiguous buffer without copying it.
        if batch.prefix.startswith(memoryview(slab)[: len(batch.prefix)]) and not any(
            array.is_deleted() for array in jax.tree.leaves(batch.decoded)
        ):
            if batch.validated:
                return batch.decoded
            statistics = batch.decoded.raw_packed8_statistics
            if not all(array_is_ready(array) for array in jax.tree.leaves(statistics)):
                return None
            if valid_statistics(statistics):
                self._batches[key] = dataclasses.replace(batch, validated=True)
                return batch.decoded

        del self._batches[key]
        self._remaining_bytes += batch.size
        return None

    def decode_or_reuse(
        self,
        key: _BatchKey,
        slab: npt.NDArray[np.uint8],
        metadata: npt.NDArray[np.uint32],
        decode: _Decoder,
    ) -> compressed_genotype.DecodedPacked8DeflateBatch | None:
        """Get a reusable full batch or defer to the ordinary policy-specific decode."""
        decoded = self.lookup(key, slab)
        if decoded is not None:
            self.hits += 1
            return decoded

        self.misses += 1
        # Two probabilities per sample, two float32 moments, a boolean mask,
        # two uint64 totals and one uint32 status per padded variant.
        expected_bytes = key.compute_variant_count * (2 * key.selected_sample_count + 8 + 1 + 16 + 4)
        if key in self._batches or expected_bytes > self._remaining_bytes:
            return None

        # Schedule rows are in physical order and may end with unused slots.
        # Widen before addition so corrupt offsets cannot wrap into the slab.
        ends = np.add(metadata[:, 0], metadata[:, 1], dtype=np.uint64)
        stop = int(np.max(ends))
        if not 0 < stop <= key.slab_size:
            return None
        decoded = decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True)
        arrays = jax.tree.leaves(decoded)
        size = sum(array.nbytes for array in arrays)
        if (
            size == expected_bytes
            and size <= self._remaining_bytes
            and decoded.imputed_dosage_square_sum is not None
            and decoded.sparse_candidate_mask is not None
            and decoded.raw_packed8_statistics.selected_sample_count == key.selected_sample_count
            and all(array.device == key.device for array in arrays)
        ):
            self._batches[key] = _ResidentBatch(
                prefix=slab[:stop].tobytes(),
                decoded=decoded,
                size=size,
                validated=False,
            )
            self._remaining_bytes -= size
        return decoded


_active: contextvars.ContextVar[Packed8Cache | None] = contextvars.ContextVar("resident_packed8", default=None)


def cache_active() -> bool:
    """Return whether the current producer has opted into a live cache."""
    cache = _active.get()
    return cache is not None and not cache._closed


@contextlib.contextmanager
def resident_packed8(*, maximum_bytes: int) -> collections.abc.Iterator[Packed8Cache]:
    """Share decoded batches across sequential analyses in the current context.

    Args:
        maximum_bytes: Positive byte limit for retained GPU array payloads.
            Keep separate headroom for JAX working memory, the output pipeline
            and allocator overhead. Exact compressed prefixes remain on the host.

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
    # Only on first reuse. Full batches have already materialized these same
    # three arrays. A trimmed tail may require one small additional copy.
    host = typing.cast("contracts.HostPacked8RawStatistics", jax.device_get(statistics))
    maximum_dosage = 2 * 255
    return (
        not np.any(host.statuses)
        and not np.any(host.dosage_sums > maximum_dosage * host.selected_sample_count)
        and not np.any(host.dosage_square_sums > maximum_dosage**2 * host.selected_sample_count)
    )


def batch_key(
    slab: npt.NDArray[np.uint8],
    metadata: npt.NDArray[np.uint32],
    selection: contracts.DeviceCompressedTransferSelection,
    compute_variant_count: int,
) -> _BatchKey | None:
    """Qualify contiguous single-device inputs and preserve every decoder parameter."""
    indices = selection.selected_sample_indices
    if (
        selection.selection_start < 0
        or not 0 < selection.selected_sample_count <= selection.source_sample_count - selection.selection_start
        or indices.shape != (0,)
        or indices.dtype != np.uint32
        or indices.is_deleted()
        or slab.ndim != 1
        or slab.dtype != np.uint8
        or not slab.flags.c_contiguous
        or metadata.ndim != 2
        or metadata.shape[1] not in (3, 4)
        or not 0 < metadata.shape[0] <= compute_variant_count
        or metadata.dtype != np.uint32
        or not metadata.flags.c_contiguous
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
        slab_size=slab.size,
        metadata_columns=metadata.shape[1],
        metadata=metadata.tobytes(),
    )


def decode_with_cache(
    *,
    compressed_slab: npt.NDArray[np.uint8],
    compressed_metadata: npt.NDArray[np.uint32],
    transfer_selection: contracts.DeviceCompressedTransferSelection,
    compute_variant_count: int,
    retain_imputed_dosage_square_sum: bool,
    collect_sparse_candidate_mask: bool,
    decode: _Decoder,
) -> compressed_genotype.DecodedPacked8DeflateBatch:
    """Reuse a validated batch or invoke the transport's upload and decode callback."""
    cache = _active.get()
    decoded = None
    if cache is not None and not cache._closed:
        key = batch_key(compressed_slab, compressed_metadata, transfer_selection, compute_variant_count)
        if key is not None:
            decoded = cache.decode_or_reuse(key, compressed_slab, compressed_metadata, decode)
    if decoded is None:
        return decode(
            retain_imputed_dosage_square_sum=retain_imputed_dosage_square_sum,
            collect_sparse_candidate_mask=collect_sparse_candidate_mask,
        )

    # Linear and binary kernels donate the moments. The large probability
    # buffer, raw integer summaries and sparse mask are read-only operands.
    square_sum = decoded.imputed_dosage_square_sum
    return dataclasses.replace(
        decoded,
        genotype_mean=decoded.genotype_mean.copy(),
        imputed_dosage_square_sum=square_sum.copy()
        if retain_imputed_dosage_square_sum and square_sum is not None
        else None,
        sparse_candidate_mask=decoded.sparse_candidate_mask if collect_sparse_candidate_mask else None,
    )
