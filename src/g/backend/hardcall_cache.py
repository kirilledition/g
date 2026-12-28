"""Reuse immutable two-bit uploads across sequential scans of one verified BGEN source."""

from __future__ import annotations

import contextlib
import contextvars
import typing
from dataclasses import dataclass

import jax

from g.backend import packed8_cache

if typing.TYPE_CHECKING:
    import collections.abc

    import numpy as np
    import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class _Range:
    generation: int
    device: jax.Device
    variant_start: int
    logical_variant_count: int
    compute_variant_count: int
    sample_count: int


@dataclass(frozen=True, slots=True)
class _Upload:
    words: jax.Array
    validation: packed8_cache.StatisticsValidation

    @property
    def reusable(self) -> bool:
        """Require a completed native scan and a live buffer without synchronizing."""
        return self.validation.complete and not self.words.is_deleted()


def single_gpu_device() -> jax.Device | None:
    """Restrict reuse to an unambiguous default GPU placement."""
    devices = jax.local_devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        return None
    configured = jax.config.jax_default_device
    return devices[0] if configured is None or configured == "gpu" or configured == devices[0] else None


class HardcallCache:
    """Retain only uploaded words, never trait-specific statistics or results."""

    def __init__(self, maximum_bytes: int) -> None:
        """Start an empty cache with a validated byte budget."""
        self._token: contextvars.Token[HardcallCache | None] | None = None
        self._maximum_bytes = maximum_bytes
        self._generation: int | None = None
        self._entries: dict[_Range, _Upload] = {}
        self.hits = 0
        self.misses = 0
        self.resident_bytes = 0

    def owns_context(self) -> bool:
        """Check the producer context even when a worker inherited its values."""
        token = self._token
        if token is None or _active.get() is not self:
            return False
        # A copied context inherits the cache reference, but cannot reset the
        # original context's token. Renew it only on the owning producer.
        try:
            _active.reset(token)
        except ValueError, RuntimeError:
            return False
        self._token = _active.set(self)
        return True

    def clear(self) -> None:
        """Release references without invalidating consumers still using the arrays."""
        self._entries.clear()
        self.resident_bytes = 0

    def transfer(
        self,
        words: npt.NDArray[np.uint32],
        sample_count: int,
        compute_variant_count: int,
        index_generation: int | None,
        variant_start: int,
        validation: packed8_cache.StatisticsValidation,
    ) -> jax.Array:
        """Reuse a verified range or queue the ordinary asynchronous upload."""
        if not self.owns_context():
            return jax.device_put(words, may_alias=False)
        if index_generation != self._generation:
            self.clear()
            self._generation = index_generation
        if (
            index_generation is None
            or index_generation <= 0
            or variant_start < 0
            or words.flags.writeable
            or not words.flags.c_contiguous
        ):
            return jax.device_put(words, may_alias=False)
        device = single_gpu_device()
        if device is None:
            return jax.device_put(words, may_alias=False)
        key = _Range(index_generation, device, variant_start, words.shape[0], compute_variant_count, sample_count)
        entry = self._entries.get(key)
        if entry is not None and entry.reusable:
            self.hits += 1
            return entry.words

        self.misses += 1
        uploaded = jax.device_put(words, may_alias=False)
        # Keep the first ranges that fit. Evicting on every miss would thrash on full scans.
        if (
            entry is None
            and self._token is not None
            and self._generation == index_generation
            and self.resident_bytes + words.nbytes <= self._maximum_bytes
            and uploaded.device == device
        ):
            self._entries[key] = _Upload(uploaded, validation)
            self.resident_bytes += words.nbytes
        return uploaded


_active: contextvars.ContextVar[HardcallCache | None] = contextvars.ContextVar("resident_hardcalls", default=None)


def begin_scan() -> HardcallCache | None:
    """Bind a sequential producer and refund abandoned uploads before new transfers."""
    cache = _active.get()
    if cache is None or not cache.owns_context() or packed8_cache.cache_active():
        return None
    for key in [key for key, entry in cache._entries.items() if not entry.reusable]:
        cache.resident_bytes -= cache._entries.pop(key).words.nbytes
    return cache


@contextlib.contextmanager
def resident_hardcalls(*, maximum_bytes: int) -> collections.abc.Iterator[HardcallCache]:
    """Share two-bit GPU buffers across sequential native scans in this context.

    Args:
        maximum_bytes: Positive byte limit for retained words. Reserve additional
            space for computation, output and allocator overhead.

    Yields:
        Cache counters. Do not share this context with concurrent producers.

    Raises:
        ValueError: If the budget is not a positive integer.

    """
    if type(maximum_bytes) is not int or maximum_bytes <= 0:
        raise ValueError("Hardcall cache maximum_bytes must be a positive integer.")
    cache = HardcallCache(maximum_bytes)
    cache._token = _active.set(cache)
    try:
        yield cache
    finally:
        _active.reset(cache._token)
        cache._token = None
        cache.clear()
