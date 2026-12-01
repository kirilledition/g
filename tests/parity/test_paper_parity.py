"""Benchmark comparisons detect cohort, orientation and statistical discrepancies."""

import typing
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import tooling.benchmark.paper_parity as comparison


@pytest.fixture
def table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "CHROM": ["22", "22", "22"],
            "GENPOS": [10, 20, 30],
            "ID": ["001", "002", "002"],
            "ALLELE0": ["A", "C", "A"],
            "ALLELE1": ["G", "T", "C"],
            "TEST": ["ADD"] * 3,
            "A1FREQ": [0.2, 0.3, 0.4],
            "N": [100, 99, 100],
            "BETA": [0.03, -1.0, 2.0],
            "SE": [0.1, 0.01, 0.1],
            "CHISQ": [1.0, 1.0, 1.0],
            "LOG10P": [1.3, 7.2, 1.0],
        },
    )


def compare(
    tmp_path: Path,
    upstream: pl.DataFrame,
    observed: pl.DataFrame,
    mode: str = "qt",
    log: str = "",
) -> dict[str, object]:
    upstream.write_csv(tmp_path / "upstream.regenie", separator=" ", null_value="NA")
    (tmp_path / "upstream.log").write_text(log)
    parts = tmp_path / "native" / "trait.run" / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    observed.drop("TEST").with_columns(
        pl.lit("score").alias("CORRECTION_METHOD"),
        pl.lit("success").alias("CORRECTION_STATUS"),
    ).write_parquet(parts / "part0.parquet")
    return comparison.compare_outputs(
        upstream_table=tmp_path / "upstream.regenie",
        upstream_log=tmp_path / "upstream.log",
        native_output_root=tmp_path / "native",
        mode=mode,
    )


def test_reordered_composite_keys_and_rounded_frequencies_pass(tmp_path: Path, table: pl.DataFrame) -> None:
    observed = table.reverse().with_columns((pl.col("A1FREQ") + 3e-7).alias("A1FREQ"))
    report = compare(tmp_path, table, observed)
    assert report["status"] == "passed"
    assert report["issues"] == []


@pytest.mark.parametrize("alteration", ["omit", "reverse", "duplicate"])
def test_variant_identity_fails_before_numeric_comparison(tmp_path: Path, table: pl.DataFrame, alteration: str) -> None:
    observed = table.slice(1)
    if alteration == "reverse":
        observed = pl.concat(
            [observed, table.head(1).with_columns(ALLELE0=pl.col("ALLELE1"), ALLELE1=pl.col("ALLELE0"))]
        )
    elif alteration == "duplicate":
        observed = pl.concat([table, table.head(1)])
    report = compare(tmp_path, table, observed)
    assert report["status"] == "failed"
    assert report["statistics"] == {}
    rows = typing.cast("dict[str, int]", report["rows"])
    if alteration == "reverse":
        assert rows["reversed_allele_pairs"] == rows["native_only"] == 1
    if alteration == "duplicate":
        assert rows["native_duplicate_keys"] == 1
    else:
        assert rows["upstream_only"] == 1
    assert "001" in Path(str(report["key_differences"])).read_text()


def test_decisions_and_nonfinite_masks_report_discrepant_rows(tmp_path: Path, table: pl.DataFrame) -> None:
    changed = table.with_columns(
        BETA=-pl.col("BETA"),
        N=pl.col("N") - 1,
        A1FREQ=pl.col("A1FREQ") + 0.02,
        SE=pl.lit(float("nan")),
        LOG10P=pl.Series([1.31, 7.31, 1.0]),
    )
    report = compare(tmp_path, table, changed)
    assert report["status"] == "failed"
    assert report["sign_mismatches"] == 3
    assert report["significance_mismatches"] == {"0.05": 1, "5e-08": 1}
    statistics = typing.cast("dict[str, comparison.StatisticSummary]", report["statistics"])
    assert statistics["SE"]["nonfinite_masks"]["nan"]["mismatched"] == 3
    assert statistics["BETA"]["median_abs_error"] == 2.0
    assert statistics["BETA"]["p99_abs_error"] == pytest.approx(3.96)
    assert statistics["BETA"]["max_abs_error"] == 4.0
    details = pl.read_csv(str(report["statistic_differences"]), separator="\t")
    assert details.get_column("mismatch_sample_count").all()
    assert details.get_column("estimated_reference_MAC").to_list() == pytest.approx([40, 59.4, 80])


def test_exclusive_boundary_and_signed_infinities(tmp_path: Path, table: pl.DataFrame) -> None:
    reference = table.with_columns(SE=pl.Series([0, float("inf"), float("-inf")], dtype=pl.Float64))
    observed = table.with_columns(SE=pl.Series([0.001, float("-inf"), float("inf")], dtype=pl.Float64))
    report = compare(tmp_path, reference, observed)
    assert report["status"] == "failed"
    statistics = typing.cast("dict[str, comparison.StatisticSummary]", report["statistics"])
    assert statistics["SE"]["outside_tolerance"] == 1
    assert statistics["SE"]["nonfinite_masks"]["posinf"]["mismatched"] == 2
    assert statistics["SE"]["nonfinite_masks"]["neginf"]["mismatched"] == 2


def test_firth_summary_requires_present_and_matching_aggregates(tmp_path: Path, table: pl.DataFrame) -> None:
    assert compare(tmp_path, table, table, "bt_firth")["status"] == "failed"
    log = "Number of tests with Firth correction : 1\nNumber of failed tests : (0/1)\n"
    report = compare(tmp_path, table, table, "bt_firth", log)
    assert report["status"] == "failed"
    assert report["corrections"] == {
        "upstream": {"correction_count": 1, "correction_failure_count": 0},
        "native": {"correction_count": 0, "correction_failure_count": 0},
    }
    assert compare(tmp_path, table, table, "bt_firth", log.replace("1", "0"))["status"] == "passed"


def test_equal_nonfinite_masks_produce_json_safe_statistics(tmp_path: Path, table: pl.DataFrame) -> None:
    table = table.with_columns(SE=pl.Series([np.nan, np.inf, -np.inf]))
    report = compare(tmp_path, table, table)
    assert report["status"] == "passed"
    statistics = typing.cast("dict[str, comparison.StatisticSummary]", report["statistics"])
    assert statistics["SE"]["max_abs_error"] is None
