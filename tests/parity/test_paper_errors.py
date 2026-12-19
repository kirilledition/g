"""SQLite-backed statistic summaries preserve the one-block NumPy results exactly."""

from __future__ import annotations

import contextlib
import sqlite3
import typing

import numpy as np
import pytest

import tooling.benchmark.paper_errors as errors

if typing.TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("size", [0, 1, 2, 3, 50, 51, 100, 101, 102, 201, 1001])
def test_disk_ranks_match_one_block_at_float_precision(tmp_path: Path, size: int) -> None:
    generator = np.random.default_rng(213)
    observed = generator.standard_normal(size)
    reference = generator.standard_normal(size)
    expected = errors.measure_column(observed, reference, 0.75)
    memory = errors.ErrorDistribution(None, "BETA", 0.75)
    memory.add(observed, reference)
    assert memory.summary() == expected
    with contextlib.closing(sqlite3.connect(tmp_path / "errors.sqlite")) as connection:
        distribution = errors.ErrorDistribution(connection, "BETA", 0.75)
        for start in range(0, size, 7):
            distribution.add(observed[start : start + 7], reference[start : start + 7])
        assert distribution.summary() == expected
        assert distribution.summary() == expected


def test_repeated_errors_shared_connection_and_transaction_ownership() -> None:
    with contextlib.closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("BEGIN")
        first = errors.ErrorDistribution(connection, "BETA", 0.5)
        second = errors.ErrorDistribution(connection, "SE", 2.0)
        first.add(np.array([0.5, 0.5, 1.0]), np.zeros(3))
        before = first.summary()
        second.add(np.array([5.0, 7.0]), np.zeros(2))
        first.add(np.array([np.nan, 0.5, 0.125, 0.25]), np.zeros(4))
        result = first.summary()
        assert before["nonfinite_masks"]["nan"]["native"] == 0
        assert result["finite_pairs"] == 6
        assert result["outside_tolerance"] == 4
        assert result["median_abs_error"] == 0.5
        assert result["max_abs_error"] == 1.0
        assert result["nonfinite_masks"]["nan"]["native"] == 1
        assert second.summary() == errors.measure_column(np.array([5.0, 7.0]), np.zeros(2), 2.0)
        assert connection.in_transaction
        connection.rollback()


def test_null_nan_and_signed_infinity_masks_accumulate_without_finite_pairs() -> None:
    observed = np.array([None, np.inf, -np.inf, np.inf, -np.inf, 0.0], dtype=np.float64)
    reference = np.array([np.nan, np.inf, -np.inf, -np.inf, np.inf, np.nan])
    with contextlib.closing(sqlite3.connect(":memory:")) as connection:
        distribution = errors.ErrorDistribution(connection, "BETA", 1.0)
        distribution.add(observed[:3], reference[:3])
        distribution.add(observed[3:], reference[3:])
        assert distribution.summary() == {
            "finite_pairs": 0,
            "median_abs_error": None,
            "p99_abs_error": None,
            "max_abs_error": None,
            "exclusive_absolute_tolerance": 1.0,
            "outside_tolerance": 0,
            "nonfinite_masks": {
                "nan": {"upstream": 2, "native": 1, "mismatched": 1},
                "posinf": {"upstream": 2, "native": 2, "mismatched": 2},
                "neginf": {"upstream": 2, "native": 2, "mismatched": 2},
            },
        }
        distribution.add(np.array([0.25]), np.zeros(1))
        result = distribution.summary()
        assert result["finite_pairs"] == 1
        assert result["max_abs_error"] == 0.25
        assert result["nonfinite_masks"]["neginf"]["mismatched"] == 2


@pytest.mark.parametrize("size", [1, 2, 100, 101, 102])
def test_overflow_stays_in_distribution_and_matches_numpy(size: int) -> None:
    observed = np.zeros(size)
    reference = np.zeros(size)
    observed[0] = np.finfo(np.float64).max
    reference[0] = -observed[0]
    with contextlib.closing(sqlite3.connect(":memory:")) as connection, np.errstate(over="ignore", invalid="ignore"):
        distribution = errors.ErrorDistribution(connection, "CHISQ", 1.0)
        distribution.add(observed[:1], reference[:1])
        distribution.add(observed[1:], reference[1:])
        result = distribution.summary()
        expected = errors.measure_column(observed, reference, 1.0)
        assert result["finite_pairs"] == size
        assert result["outside_tolerance"] == 1
        assert result["max_abs_error"] == np.inf
        assert result["median_abs_error"] == expected["median_abs_error"]
        np.testing.assert_equal(result["p99_abs_error"], expected["p99_abs_error"])
        assert result["nonfinite_masks"]["posinf"]["native"] == 0


def test_in_memory_rejects_multiple_blocks_including_an_empty_first_block() -> None:
    distribution = errors.ErrorDistribution(None, "SE", 0.25)
    distribution.add(np.zeros(0), np.zeros(0))
    with pytest.raises(ValueError, match="single block"):
        distribution.add(np.zeros(1), np.zeros(1))


def test_even_median_uses_numpy_mean_of_middle_pair_on_overflow() -> None:
    observed = np.full(2, np.finfo(np.float64).max, dtype=np.float64)
    with contextlib.closing(sqlite3.connect(":memory:")) as connection, np.errstate(over="ignore"):
        distribution = errors.ErrorDistribution(connection, "SE", 1.0)
        distribution.add(observed, np.zeros(2))
        result = distribution.summary()
        assert result == errors.measure_column(observed, np.zeros(2), 1.0)
        assert result["median_abs_error"] == np.inf
        assert result["p99_abs_error"] == np.finfo(np.float64).max


def test_mask_accumulation_accepts_empty_totals_without_aliasing_input() -> None:
    total: dict[str, dict[str, int]] = {}
    block = {"nan": {"upstream": 5, "native": 3, "mismatched": 2}}
    errors.add_nonfinite_counts(total, block)
    errors.add_nonfinite_counts(total, block)
    assert total == {"nan": {"upstream": 10, "native": 6, "mismatched": 4}}
    assert block == {"nan": {"upstream": 5, "native": 3, "mismatched": 2}}
