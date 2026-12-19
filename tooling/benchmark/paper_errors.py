"""Exact error summaries for one aligned statistic, in memory or backed by SQLite."""

from __future__ import annotations

import copy
import math
import typing

import numpy as np

import tests.parity.harness as parity

if typing.TYPE_CHECKING:
    import sqlite3

    import numpy.typing as npt


class StatisticSummary(typing.TypedDict):
    """Error distribution and threshold counts for one aligned statistic."""

    finite_pairs: int
    median_abs_error: float | None
    p99_abs_error: float | None
    max_abs_error: float | None
    exclusive_absolute_tolerance: float
    outside_tolerance: int
    nonfinite_masks: dict[str, dict[str, int]]


def add_nonfinite_counts(total: dict[str, dict[str, int]], block: dict[str, dict[str, int]]) -> None:
    """Accumulate the upstream, native and mismatch counts in each nonfinite mask."""
    for category, counts in block.items():
        target = total.setdefault(category, {})
        for name, count in counts.items():
            target[name] = target.get(name, 0) + count


def paired_errors(
    observed: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Select finite inputs before subtraction, retaining any resulting overflow."""
    finite = np.isfinite(observed) & np.isfinite(reference)
    return np.abs(observed[finite] - reference[finite])


def measure_column(
    observed: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    tolerance: float,
) -> StatisticSummary:
    """Summarize finite differences and distinguish NaN and both signs of infinity."""
    differences = paired_errors(observed, reference)
    return {
        "finite_pairs": int(differences.size),
        "median_abs_error": float(np.median(differences)) if differences.size else None,
        "p99_abs_error": float(np.quantile(differences, 0.99)) if differences.size else None,
        "max_abs_error": float(np.max(differences)) if differences.size else None,
        "exclusive_absolute_tolerance": tolerance,
        "outside_tolerance": int(np.count_nonzero(differences >= tolerance)),
        "nonfinite_masks": parity.nonfinite_counts(observed, reference),
    }


class ErrorDistribution:
    """Collect one statistic per column name on a caller-owned connection."""

    def __init__(self, connection: sqlite3.Connection | None, column: str, tolerance: float) -> None:
        """Prepare the one-block summary or the shared indexed error table."""
        self.connection = connection
        self.column = column
        empty = np.empty(0, dtype=np.float64)
        self.totals = measure_column(empty, empty, tolerance)
        self.received_block = False
        if connection is not None:
            connection.execute("CREATE TABLE IF NOT EXISTS paper_errors (column TEXT NOT NULL, error REAL NOT NULL)")
            connection.execute("CREATE INDEX IF NOT EXISTS paper_error_ranks ON paper_errors (column, error)")

    def add(self, observed: npt.NDArray[np.float64], reference: npt.NDArray[np.float64]) -> None:
        """Record one aligned block, preserving duplicates and all nonfinite mask counts."""
        tolerance = self.totals["exclusive_absolute_tolerance"]
        if self.connection is None:
            if self.received_block:
                raise ValueError("In-memory error summaries accept a single block")
            self.totals = measure_column(observed, reference, tolerance)
            self.received_block = True
            return

        differences = paired_errors(observed, reference)
        add_nonfinite_counts(self.totals["nonfinite_masks"], parity.nonfinite_counts(observed, reference))
        if not differences.size:
            return
        self.connection.executemany(
            "INSERT INTO paper_errors (column, error) VALUES (?, ?)",
            ((self.column, float(error)) for error in differences),
        )
        self.totals["finite_pairs"] += int(differences.size)
        self.totals["outside_tolerance"] += int(np.count_nonzero(differences >= tolerance))
        maximum = float(np.max(differences))
        current = self.totals["max_abs_error"]
        self.totals["max_abs_error"] = maximum if current is None else max(current, maximum)

    def summary(self) -> StatisticSummary:
        """Read at most two ordered errors per statistic and interpolate with NumPy."""
        result = copy.deepcopy(self.totals)
        count = result["finite_pairs"]
        connection = self.connection
        if connection is None or not count:
            return result

        def neighbors(lower_rank: int, limit: int) -> npt.NDArray[np.float64]:
            """Scan from the upper tail so p99 skips about one percent of the covering index."""
            size = min(limit, count - lower_rank)
            rows = connection.execute(
                "SELECT error FROM paper_errors WHERE column = ? ORDER BY error DESC LIMIT ? OFFSET ?",
                (self.column, size, count - lower_rank - size),
            )
            return np.fromiter((float(row[0]) for row in rows), dtype=np.float64, count=size)[::-1]

        middle = neighbors((count - 1) // 2, 1 if count % 2 else 2)
        result["median_abs_error"] = float(np.median(middle))
        position = (count - 1) * 0.99
        lower = math.floor(position)
        # Keep the upper neighbor even at an integer rank to match NumPy's handling of overflow.
        result["p99_abs_error"] = float(np.quantile(neighbors(lower, 2), position - lower))
        return result
