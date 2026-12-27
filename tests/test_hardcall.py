"""Exact full-sample two-bit transfer and packed8 reconstruction."""

from __future__ import annotations

import typing

import numpy as np
import pytest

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
    pending = backend.transfer_hardcalls(words, sample_count, len(padded_calls))
    del words
    pending.wait_until_ready()
    observed = backend.resolve_genotypes(pending)
    assert observed.packed8 and not observed.borrows_cached_moments
    assert observed.reservation is None
    assert not observed.genotype_values.committed
    assert observed.genotype_values.dtype == np.uint8
    np.testing.assert_array_equal(np.asarray(observed.genotype_values), expected.pairs)
    expected_mean = (
        expected.means if backend.retain_compressed_imputed_dosage_square_sum else expected.means.astype(np.float32)
    )
    np.testing.assert_array_equal(np.asarray(observed.genotype_mean), expected_mean, strict=True)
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
            np.asarray(observed.imputed_dosage_square_sum),
            expected.floating_square_sums,
            strict=True,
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
    observed = backend.resolve_genotypes(backend.transfer_hardcalls(words, sample_count, 1))
    statistics = observed.raw_packed8_statistics
    assert statistics is not None
    assert int(statistics.dosage_square_sums[0]) == sample_count * 510**2


def test_hardcall_status_rejects_reserved_pairs_and_trailing_bits() -> None:
    """A reserved code in any lane or set padding bit invalidates only the affected row."""
    words = np.asarray([[3, 0], [3 << 30, 0], [0, 2], [0, 3], [0, 1 << 2], [0, 1 << 31]], dtype=np.uint32)
    backend = tests.test_jax_backend.build_binary_score_backend()
    observed = backend.resolve_genotypes(backend.transfer_hardcalls(words, 17, 7))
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
        backend.transfer_hardcalls(np.zeros(shape, dtype=np.uint32), samples, width)


def test_hardcall_rejects_wrong_word_dtype() -> None:
    backend = tests.test_jax_backend.build_binary_score_backend()
    values = typing.cast("npt.NDArray[np.uint32]", np.zeros((1, 1), dtype=np.uint16))
    with pytest.raises(ValueError, match="hardcall"):
        backend.transfer_hardcalls(values, 16, 1)
