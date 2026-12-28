"""Exact full-sample two-bit transfer and packed8 reconstruction."""

from __future__ import annotations

import concurrent.futures
import contextvars
import typing

import jax
import numpy as np
import pytest

import g.backend.hardcall_cache
import g.backend.packed8_cache
import tests.test_jax_backend
import tests.test_shared_compressed_genotype
from g.compute.common import hardcall

if typing.TYPE_CHECKING:
    import collections.abc

    import numpy.typing as npt

    from g.backend import transport


def encode_calls(calls: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint32]:
    """Encode independently, with the first call in the low pair of bits."""
    variants, samples = calls.shape
    words = np.zeros((variants, (samples + 15) // 16), dtype=np.uint32)
    for position in range(16):
        column = calls[:, position::16].astype(np.uint32)
        words[:, : column.shape[1]] |= column << (2 * position)
    return words


@pytest.mark.parametrize(
    "build_backend",
    [
        tests.test_jax_backend.build_linear_backend,
        tests.test_jax_backend.build_binary_score_backend,
        tests.test_jax_backend.build_firth_backend,
    ],
)
@pytest.mark.parametrize("sample_count", [112, 117])
def test_hardcall_operands_match_packed8(
    build_backend: collections.abc.Callable[[], transport.BackendTransport], sample_count: int
) -> None:
    """Cover whole and partial words, both allele orientations, the sparse threshold and padded rows."""
    calls = np.zeros((7, sample_count), dtype=np.uint8)
    calls[1, :49] = 1
    calls[2, :50] = 1
    calls[3:6] = 2 - calls[:3]
    calls[6] = np.arange(sample_count, dtype=np.uint8) % 3
    logical_rows = calls.shape[0]
    padded_calls = np.pad(calls, ((0, 2), (0, 0)))
    probabilities = np.asarray([[255, 0], [0, 255], [0, 0]], dtype=np.uint8)[padded_calls]
    expected = tests.test_shared_compressed_genotype.select_reference(
        probabilities,
        np.zeros(len(padded_calls), dtype=np.uint32),
        list(range(sample_count)),
        logical_rows,
    )

    backend = build_backend()
    words = encode_calls(calls)
    # The native owner is immutable. The CPU runtime can retain a zero-copy
    # view even after readiness, so release the producer reference as Rust does.
    words.flags.writeable = False
    pending = backend.transfer_hardcalls(words, sample_count, len(padded_calls), None, 0)
    del words
    pending.wait_until_ready()
    observed = backend.resolve_genotypes(pending)
    assert observed.packed8 and not observed.borrows_cached_moments
    assert observed.reservation is None
    assert not observed.genotype_values.committed
    assert observed.genotype_values.dtype == np.uint8
    np.testing.assert_array_equal(np.asarray(observed.genotype_values), expected.pairs)
    np.testing.assert_array_equal(np.asarray(observed.genotype_mean).view(np.uint32), expected.means.view(np.uint32))
    statistics = observed.raw_packed8_statistics
    assert statistics is not None and statistics.selected_sample_count == sample_count
    assert statistics.dosage_sums.dtype == statistics.dosage_square_sums.dtype == np.uint64
    assert statistics.statuses.dtype == np.uint32
    np.testing.assert_array_equal(np.asarray(statistics.dosage_sums), expected.sums)
    np.testing.assert_array_equal(np.asarray(statistics.dosage_square_sums), expected.square_sums)
    np.testing.assert_array_equal(np.asarray(statistics.statuses), expected.statuses)
    if backend.retain_compressed_imputed_dosage_square_sum:
        assert observed.imputed_dosage_square_sum is not None
        np.testing.assert_array_equal(
            np.asarray(observed.imputed_dosage_square_sum).view(np.uint32),
            expected.floating_square_sums.view(np.uint32),
        )
    else:
        assert observed.imputed_dosage_square_sum is None
    if backend.collect_compressed_sparse_candidate_mask:
        assert observed.sparse_candidate_mask is not None
        np.testing.assert_array_equal(np.asarray(observed.sparse_candidate_mask), expected.sparse)
    else:
        assert observed.sparse_candidate_mask is None


def test_hardcall_square_sum_widens_before_scaling() -> None:
    """The square sum of a large alternate-only row exceeds uint32."""
    sample_count = 16_513
    words = encode_calls(np.full((1, sample_count), 2, dtype=np.uint8))
    backend = tests.test_jax_backend.build_linear_backend()
    observed = backend.resolve_genotypes(backend.transfer_hardcalls(words, sample_count, 1, None, 0))
    statistics = observed.raw_packed8_statistics
    assert statistics is not None
    assert int(statistics.dosage_square_sums[0]) == sample_count * 510**2


def test_hardcall_status_rejects_reserved_pairs_and_trailing_bits() -> None:
    """A reserved code in any lane or set padding bit invalidates only the affected row."""
    words = np.asarray([[3, 0], [3 << 30, 0], [0, 2], [0, 3], [0, 1 << 2], [0, 1 << 31]], dtype=np.uint32)
    backend = tests.test_jax_backend.build_binary_score_backend()
    observed = backend.resolve_genotypes(backend.transfer_hardcalls(words, 17, 7, None, 0))
    statistics = observed.raw_packed8_statistics
    assert statistics is not None
    invalid = hardcall.INVALID_ENCODING_STATUS
    assert invalid != 0
    np.testing.assert_array_equal(np.asarray(statistics.statuses), [invalid, invalid, 0, invalid, invalid, invalid, 0])


@pytest.mark.parametrize(
    ("shape", "samples", "width"),
    [((0, 1), 16, 2), ((1, 1), 0, 2), ((1,), 16, 1), ((1, 1), 17, 1), ((1, 2), 16, 1), ((2, 1), 16, 1)],
)
def test_hardcall_shape_is_checked_before_transfer(shape: tuple[int, ...], samples: int, width: int) -> None:
    backend = tests.test_jax_backend.build_binary_score_backend()
    with pytest.raises(ValueError, match="hardcall"):
        backend.transfer_hardcalls(np.zeros(shape, dtype=np.uint32), samples, width, None, 0)


def test_hardcall_rejects_wrong_word_dtype() -> None:
    backend = tests.test_jax_backend.build_binary_score_backend()
    values = typing.cast("npt.NDArray[np.uint32]", np.zeros((1, 1), dtype=np.uint16))
    with pytest.raises(ValueError, match="hardcall"):
        backend.transfer_hardcalls(values, 16, 1, None, 0)


@pytest.fixture
def hardcall_words(monkeypatch: pytest.MonkeyPatch) -> npt.NDArray[np.uint32]:
    """Exercise the device cache with real JAX buffers even in CPU-only tests."""
    monkeypatch.setattr(g.backend.hardcall_cache, "single_gpu_device", lambda: jax.devices()[0])
    words = np.asarray([[1, 0], [2, 1], [0, 2]], dtype=np.uint32)
    words.flags.writeable = False
    return words


@pytest.mark.parametrize("budget", [0, -1, True, 1.25])
def test_resident_hardcalls_reject_invalid_budget(budget: int) -> None:
    with (
        pytest.raises(ValueError, match="positive integer"),
        g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=budget),
    ):
        pytest.fail("invalid budget was accepted")


def test_resident_hardcalls_reuse_verified_tail_across_traits(hardcall_words: npt.NDArray[np.uint32]) -> None:
    """Retain only logical rows and share the verified device words with both other traits."""
    outside = tests.test_jax_backend.build_linear_backend()
    with g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=hardcall_words.nbytes) as cache:
        outside.transfer_hardcalls(hardcall_words, 17, 4, 1, 8)
        assert cache.resident_bytes == 0
        score = tests.test_jax_backend.build_binary_score_backend()
        initial = score.transfer_hardcalls(hardcall_words, 17, 4, 1, 8)
        score.packed8_validation.complete = True
        assert cache.resident_bytes == hardcall_words.nbytes
        assert cache.misses == 1

        next_words = hardcall_words.copy()
        next_words.flags.writeable = False
        quantitative = tests.test_jax_backend.build_linear_backend()
        assert quantitative.transfer_hardcalls(next_words, 17, 4, 1, 8).words is initial.words
        quantitative.packed8_validation.complete = True
        firth = tests.test_jax_backend.build_firth_backend()
        assert firth.transfer_hardcalls(next_words, 17, 4, 1, 8).words is initial.words
        assert cache.hits == 2
        assert cache.misses == 1

    assert cache.resident_bytes == 0
    np.testing.assert_array_equal(np.asarray(initial.words), hardcall_words)
    assert firth.transfer_hardcalls(next_words, 17, 4, 1, 8).words is not initial.words
    assert cache.hits == 2
    assert cache.resident_bytes == 0


def test_resident_hardcalls_isolate_copied_thread_context(hardcall_words: npt.NDArray[np.uint32]) -> None:
    """A copied context cannot consume or replace the owner's verified ranges."""
    with g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=hardcall_words.nbytes) as cache:
        owner = tests.test_jax_backend.build_linear_backend()
        initial = owner.transfer_hardcalls(hardcall_words, 17, 4, 1, 0)
        owner.packed8_validation.complete = True
        copied = contextvars.copy_context()
        assert copied.run(g.backend.hardcall_cache.begin_scan) is None

        def check_worker() -> None:
            assert g.backend.hardcall_cache.begin_scan() is None
            pending = owner.transfer_hardcalls(hardcall_words, 17, 4, 2, 0)
            assert pending.words is not initial.words

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(copied.run, check_worker).result()
        assert cache.misses == 1
        assert owner.transfer_hardcalls(hardcall_words, 17, 4, 1, 0).words is initial.words
        assert cache.hits == 1


def test_resident_hardcalls_require_single_gpu(
    monkeypatch: pytest.MonkeyPatch, hardcall_words: npt.NDArray[np.uint32]
) -> None:
    monkeypatch.setattr(g.backend.hardcall_cache, "single_gpu_device", lambda: None)
    with g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=hardcall_words.nbytes) as cache:
        backend = tests.test_jax_backend.build_binary_score_backend()
        observed = backend.transfer_hardcalls(hardcall_words, 17, 4, 1, 0)
        np.testing.assert_array_equal(np.asarray(observed.words), hardcall_words)
        assert cache.resident_bytes == 0


def test_resident_hardcalls_defer_to_packed8_cache(hardcall_words: npt.NDArray[np.uint32]) -> None:
    """A scan should bind only one of the two device caches."""
    with g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=hardcall_words.nbytes) as cache:
        with g.backend.packed8_cache.resident_packed8(maximum_bytes=hardcall_words.nbytes):
            backend = tests.test_jax_backend.build_linear_backend()
            pending = backend.transfer_hardcalls(hardcall_words, 17, 4, 1, 0)
            np.testing.assert_array_equal(np.asarray(pending.words), hardcall_words)
            assert cache.resident_bytes == 0
        next_backend = tests.test_jax_backend.build_linear_backend()
        next_backend.transfer_hardcalls(hardcall_words, 17, 4, 1, 0)
        assert cache.resident_bytes == hardcall_words.nbytes


@pytest.mark.parametrize(("generation", "start"), [(None, 0), (0, 0), (-1, 0), (1, -1)])
def test_resident_hardcalls_bypass_invalid_ranges(
    hardcall_words: npt.NDArray[np.uint32], generation: int | None, start: int
) -> None:
    with g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=hardcall_words.nbytes) as cache:
        backend = tests.test_jax_backend.build_binary_score_backend()
        observed = backend.transfer_hardcalls(hardcall_words, 17, 4, generation, start)
        np.testing.assert_array_equal(np.asarray(observed.words), hardcall_words)
        assert cache.resident_bytes == 0


def test_resident_hardcalls_require_immutable_contiguous_words(hardcall_words: npt.NDArray[np.uint32]) -> None:
    with g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=hardcall_words.nbytes) as cache:
        backend = tests.test_jax_backend.build_binary_score_backend()
        original = backend.transfer_hardcalls(hardcall_words, 17, 4, 1, 0)
        backend.packed8_validation.complete = True
        for words in (hardcall_words.copy(), hardcall_words[::-1]):
            retry = tests.test_jax_backend.build_binary_score_backend()
            observed = retry.transfer_hardcalls(words, 17, 4, 1, 0)
            assert observed.words is not original.words
            np.testing.assert_array_equal(np.asarray(observed.words), words)
        assert cache.hits == 0


@pytest.mark.parametrize("generation", [None, 2])
def test_resident_hardcalls_drop_prior_generation(
    hardcall_words: npt.NDArray[np.uint32], generation: int | None
) -> None:
    """An unverified index or a replacement index must invalidate every previous range."""
    with g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=3 * hardcall_words.nbytes) as cache:
        first = tests.test_jax_backend.build_linear_backend()
        first.transfer_hardcalls(hardcall_words, 17, 4, 1, 0)
        first.transfer_hardcalls(hardcall_words, 17, 4, 1, 4)
        first.packed8_validation.complete = True
        assert cache.resident_bytes == 2 * hardcall_words.nbytes
        second = tests.test_jax_backend.build_linear_backend()
        replacement = hardcall_words[::-1].copy()
        replacement.flags.writeable = False
        observed = second.transfer_hardcalls(replacement, 17, 4, generation, 0)
        np.testing.assert_array_equal(np.asarray(observed.words), replacement)
        assert cache.resident_bytes == (0 if generation is None else hardcall_words.nbytes)
        assert cache.hits == 0


@pytest.mark.parametrize(
    ("rows", "samples", "width", "start"),
    [(2, 17, 4, 0), (3, 18, 4, 0), (3, 17, 3, 0), (3, 17, 4, 4)],
)
def test_resident_hardcalls_require_matching_layout_and_position(
    hardcall_words: npt.NDArray[np.uint32], rows: int, samples: int, width: int, start: int
) -> None:
    with g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=hardcall_words.nbytes) as cache:
        first = tests.test_jax_backend.build_linear_backend()
        original = first.transfer_hardcalls(hardcall_words, 17, 4, 1, 0)
        first.packed8_validation.complete = True
        second = tests.test_jax_backend.build_linear_backend()
        observed = second.transfer_hardcalls(hardcall_words[:rows], samples, width, 1, start)
        assert observed.words is not original.words
        np.testing.assert_array_equal(np.asarray(observed.words), hardcall_words[:rows])
        assert cache.hits == 0
        assert cache.resident_bytes <= hardcall_words.nbytes


def test_resident_hardcalls_stream_oversized_block_and_retain_tail(hardcall_words: npt.NDArray[np.uint32]) -> None:
    tail = hardcall_words[:1]
    with g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=tail.nbytes) as cache:
        first = tests.test_jax_backend.build_linear_backend()
        full = first.transfer_hardcalls(hardcall_words, 17, 3, 1, 0)
        assert cache.resident_bytes == 0
        partial = first.transfer_hardcalls(tail, 17, 3, 1, 3)
        assert cache.resident_bytes == tail.nbytes
        first.packed8_validation.complete = True
        second = tests.test_jax_backend.build_linear_backend()
        assert second.transfer_hardcalls(hardcall_words, 17, 3, 1, 0).words is not full.words
        assert second.transfer_hardcalls(tail, 17, 3, 1, 3).words is partial.words
        assert cache.hits == 1


@pytest.mark.parametrize("deleted", [False, True])
def test_resident_hardcalls_replace_failed_or_deleted_uploads(
    hardcall_words: npt.NDArray[np.uint32], *, deleted: bool
) -> None:
    """Neither an interrupted scan nor a deleted device buffer may consume the retry budget."""
    with g.backend.hardcall_cache.resident_hardcalls(maximum_bytes=hardcall_words.nbytes) as cache:
        failed = tests.test_jax_backend.build_binary_score_backend()
        initial = failed.transfer_hardcalls(hardcall_words, 17, 4, 1, 0)
        assert cache.resident_bytes == hardcall_words.nbytes
        if deleted:
            failed.packed8_validation.complete = True
            initial.words.delete()
        retry = tests.test_jax_backend.build_binary_score_backend()
        assert cache.resident_bytes == 0
        replacement = retry.transfer_hardcalls(hardcall_words, 17, 4, 1, 0)
        np.testing.assert_array_equal(np.asarray(replacement.words), hardcall_words)
        assert replacement.words is not initial.words
        assert cache.hits == 0
        assert cache.resident_bytes == hardcall_words.nbytes
        retry.packed8_validation.complete = True
        verified = tests.test_jax_backend.build_binary_score_backend()
        assert verified.transfer_hardcalls(hardcall_words, 17, 4, 1, 0).words is replacement.words
        assert cache.hits == 1
