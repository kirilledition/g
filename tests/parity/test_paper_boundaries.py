"""Exercise the public paper comparison contract at the Parquet and JSON boundaries."""

import hashlib
import json
import typing
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet
import pytest

import tests.parity.test_paper_parity as cases
import tooling.benchmark.paper_parity as comparison

table = cases.table


@pytest.fixture
def native_part(tmp_path: Path, table: pl.DataFrame) -> Path:
    """Start from the same known-good inputs on both routes."""
    assert cases.compare(tmp_path, table, table)["status"] == "passed"
    return tmp_path / "native" / "trait.run" / "parts" / "part0.parquet"


def assert_unreadable(tmp_path: Path) -> None:
    for scratch in (None, tmp_path / "scratch"):
        with pytest.raises(ValueError):
            cases.run_saved(tmp_path, scratch, strict=True)
        assert not list((tmp_path / "native").glob("parity-*.tsv"))
    assert list((tmp_path / "scratch").iterdir()) == [tmp_path / "scratch" / "keep"]


def test_mixed_position_types_across_parts_are_rejected(tmp_path: Path, native_part: Path) -> None:
    original = pl.read_parquet(native_part)
    original.head(1).write_parquet(native_part)
    original.slice(1).with_columns(pl.col("GENPOS").cast(pl.Float64)).write_parquet(
        native_part.with_name("part1.parquet")
    )
    assert_unreadable(tmp_path)


def test_fractional_position_cannot_silently_match_an_integer(tmp_path: Path, native_part: Path) -> None:
    original = pl.read_parquet(native_part)
    original.with_columns(GENPOS=pl.Series([10.0, 20.9, 30.0])).write_parquet(native_part)
    assert_unreadable(tmp_path)


@pytest.mark.parametrize("dtype", [pl.Boolean, pl.Decimal(precision=12, scale=1)])
def test_unsupported_coordinate_types_are_rejected(
    tmp_path: Path, native_part: Path, dtype: pl.DataType | type[pl.DataType]
) -> None:
    original = pl.read_parquet(native_part)
    original.with_columns(pl.col("GENPOS").cast(dtype)).write_parquet(native_part)
    assert_unreadable(tmp_path)


def test_unrelated_binary_column_changes_only_source_hash(tmp_path: Path, native_part: Path) -> None:
    expected = cases.compare_saved(tmp_path, "qt", strict=True)
    decisions = Path(str(expected["decision_table"])).read_bytes()
    original = pl.read_parquet(native_part)
    original.with_columns(UNUSED=pl.Series([b"\xff\x00", None, b"other"], dtype=pl.Binary)).write_parquet(native_part)
    hashes = typing.cast("dict[str, str]", expected["output_sha256"])
    hashes[str(native_part)] = hashlib.sha256(native_part.read_bytes()).hexdigest()
    actual = cases.compare_saved(tmp_path, "qt", strict=True)
    assert actual == expected
    assert Path(str(actual["decision_table"])).read_bytes() == decisions


def test_unreadable_data_page_with_intact_footer_is_rejected(tmp_path: Path, native_part: Path) -> None:
    footer = pyarrow.parquet.read_metadata(native_part)
    position = footer.row_group(0).column(footer.schema.names.index("GENPOS"))
    with native_part.open("r+b") as stream:
        # Stop the compact-encoded page header before any required fields.
        stream.seek(position.data_page_offset)
        stream.write(b"\x00")
    assert pyarrow.parquet.read_metadata(native_part).equals(footer)
    assert_unreadable(tmp_path)


def test_successful_retry_removes_only_obsolete_evidence(tmp_path: Path, native_part: Path) -> None:
    original = pl.read_parquet(native_part)
    output = tmp_path / "native"
    notes = output / "parity-notes.tsv"
    notes.write_bytes(b"user data\n")

    def compare(scratch: Path | None, *, strict: bool) -> dict[str, object]:
        # The shared test helper clears old evidence. Here the comparator must do that itself.
        return comparison.compare_outputs(
            mode="qt",
            upstream_table=tmp_path / "upstream.regenie",
            upstream_log=tmp_path / "upstream.log",
            native_output_root=output,
            parity_scratch=scratch,
            strict=strict,
        )

    for scratch in (None, tmp_path / "scratch"):
        for changed, fields in (
            (original.slice(1), ["key_differences"]),
            (original.with_columns(BETA=-pl.col("BETA")), ["decision_table", "statistic_differences"]),
        ):
            changed.write_parquet(native_part)
            failed = compare(scratch, strict=True)
            assert failed["status"] == "failed"
            stale = [Path(str(failed[field])) for field in fields]
            assert all(path.is_file() for path in stale)
            original.write_parquet(native_part)
            passed = compare(scratch, strict=False)
            assert passed["status"] == "passed"
            assert {"key_differences", "decision_table", "statistic_differences"}.isdisjoint(passed)
            assert all(not path.exists() for path in stale)
            assert notes.read_bytes() == b"user data\n"


def test_overflow_fails_agreement_and_preserves_json_counts(tmp_path: Path, table: pl.DataFrame) -> None:
    upstream = table.with_columns(BETA=pl.Series([1e308, -1.0, 2.0]))
    observed = table.with_columns(BETA=pl.Series([-1e308, -1.0, 2.0]))
    # compare serializes both reports with allow_nan=False and compares all evidence bytes.
    with np.errstate(over="ignore", invalid="ignore"):
        report = cases.compare(tmp_path, upstream, observed, strict=True)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["status"] == "failed"
    assert report["gates"] == {"identity": "passed", "validity": "passed", "agreement": "failed", "decisions": "failed"}
    assert report["sign_mismatches"] == 1
    statistics = typing.cast("dict[str, comparison.StatisticSummary]", report["statistics"])
    beta = statistics["BETA"]
    assert beta["finite_pairs"] == 3
    assert beta["outside_tolerance"] == 1
    assert beta["median_abs_error"] == 0.0
    assert beta["p99_abs_error"] is None
    assert beta["max_abs_error"] is None
