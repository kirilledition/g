"""Benchmark comparisons detect cohort, orientation and statistical discrepancies."""

import json
import typing
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import tooling.benchmark.paper_matrix as matrix
import tooling.benchmark.paper_parity as comparison
import tooling.benchmark.regenie_step2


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
    scores: pl.DataFrame | None = None,
) -> dict[str, object]:
    upstream.write_csv(tmp_path / "upstream.regenie", separator=" ", null_value="NA")
    (tmp_path / "upstream.log").write_text(log)
    parts = tmp_path / "native" / "trait.run" / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    if "CORRECTION_METHOD" not in observed.columns:
        observed = observed.with_columns(CORRECTION_METHOD=pl.lit("score"))
    if "CORRECTION_STATUS" not in observed.columns:
        observed = observed.with_columns(CORRECTION_STATUS=pl.lit("success"))
    observed.drop("TEST").write_parquet(parts / "part0.parquet")
    if scores is not None:
        scores.write_csv(tmp_path / "scores.regenie", separator=" ", null_value="NA")
    return comparison.compare_outputs(
        upstream_table=tmp_path / "upstream.regenie",
        upstream_log=tmp_path / "upstream.log",
        native_output_root=tmp_path / "native",
        mode=mode,
        upstream_score_table=tmp_path / "scores.regenie" if scores is not None else None,
    )


@pytest.mark.parametrize("native", [False, True], ids=["regenie_csv", "native_parquet"])
def test_bracketed_path_preserves_effect_mismatch(tmp_path: Path, table: pl.DataFrame, *, native: bool) -> None:
    """A matching sibling must not hide changed effects in the requested panel."""
    sibling = tmp_path / "panel1"
    requested = tmp_path / "panel[1]"
    sibling.mkdir()
    requested.mkdir()
    assert compare(sibling, table, table)["status"] == "passed"
    changed = table.with_columns(BETA=-pl.col("BETA"))
    report = compare(requested, table if native else changed, changed if native else table)
    assert report["status"] == "failed"
    assert report["sign_mismatches"] == table.height


def test_bracketed_path_preserves_firth_score_mismatch(tmp_path: Path, table: pl.DataFrame) -> None:
    """A matching sibling's score table must not replace the requested Firth evidence."""
    sibling = tmp_path / "panel1"
    requested = tmp_path / "panel[1]"
    sibling.mkdir()
    requested.mkdir()
    log = "Number of tests with Firth correction : 0\nNumber of failed tests : (0/0)\n"
    scores = table.with_columns(LOG10P=pl.lit(1.0))
    assert compare(sibling, table, table, "bt_firth", log, scores)["status"] == "passed"
    report = compare(requested, table, table, "bt_firth", log, table)
    assert report["status"] == "failed"
    assert typing.cast("dict[str, object]", report["firth_candidates"])["mismatched"] == 1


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
    assert report["gates"] == {
        "identity": "failed",
        "validity": "not_evaluated",
        "agreement": "not_evaluated",
        "decisions": "not_evaluated",
    }
    rows = typing.cast("dict[str, int]", report["rows"])
    if alteration == "reverse":
        assert rows["reversed_allele_pairs"] == rows["native_only"] == 1
    if alteration == "duplicate":
        assert rows["native_duplicate_keys"] == 1
    else:
        assert rows["upstream_only"] == 1
    assert "001" in Path(str(report["key_differences"])).read_text()


def test_duplicate_key_across_parquet_parts_fails(tmp_path: Path, table: pl.DataFrame) -> None:
    assert compare(tmp_path, table, table)["status"] == "passed"
    parts = tmp_path / "native" / "trait.run" / "parts"
    pl.read_parquet(parts / "part0.parquet", glob=False).head(1).write_parquet(parts / "part1.parquet")
    report = comparison.compare_outputs(
        mode="qt",
        upstream_table=tmp_path / "upstream.regenie",
        upstream_log=tmp_path / "upstream.log",
        native_output_root=tmp_path / "native",
    )
    assert report["status"] == "failed"
    assert typing.cast("dict[str, int]", report["rows"])["native_duplicate_keys"] == 1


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
    assert statistics["BETA"]["median_abs_error"] == pytest.approx(2.0)
    assert statistics["BETA"]["p99_abs_error"] == pytest.approx(3.96)
    assert statistics["BETA"]["max_abs_error"] == pytest.approx(4.0)
    details = pl.read_csv(str(report["statistic_differences"]), separator="\t", glob=False)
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
    no_corrections = log.replace("1", "0")
    missing = compare(tmp_path, table, table, "bt_firth", no_corrections)
    assert missing["status"] == "failed"
    assert typing.cast("dict[str, str]", missing["gates"])["decisions"] == "failed"
    assert "No upstream score-only table" in typing.cast("list[str]", missing["issues"])
    scores = table.with_columns(LOG10P=pl.lit(1.0))
    assert compare(tmp_path, table, table, "bt_firth", no_corrections, scores)["status"] == "passed"


def test_equal_nonfinite_masks_fail_without_fabricating_zero_error(tmp_path: Path, table: pl.DataFrame) -> None:
    table = table.with_columns(SE=pl.Series([np.nan, np.inf, -np.inf]))
    report = compare(tmp_path, table, table)
    assert report["status"] == "failed"
    assert "No finite pairs for SE" in typing.cast("list[str]", report["issues"])
    statistics = typing.cast("dict[str, comparison.StatisticSummary]", report["statistics"])
    assert statistics["SE"]["max_abs_error"] is None
    assert statistics["SE"]["finite_pairs"] == 0
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    ("column", "value"),
    [("SE", 0.0), ("LOG10P", -0.1), ("CHISQ", -1.0), ("BETA", np.nan), ("SE", np.inf), ("A1FREQ", 1.1)],
)
def test_shared_invalid_success_fails_among_valid_rows(
    tmp_path: Path, table: pl.DataFrame, column: str, value: float
) -> None:
    invalid = table.with_columns(pl.when(pl.col("GENPOS") == 10).then(value).otherwise(pl.col(column)).alias(column))
    report = compare(tmp_path, invalid, invalid.reverse())
    assert report["status"] == "failed"
    gates = typing.cast("dict[str, str]", report["gates"])
    assert gates["agreement"] == "passed"
    assert gates["validity"] == "failed"
    details = pl.read_csv(str(report["statistic_differences"]), separator="\t", glob=False)
    assert details.get_column("GENPOS").to_list() == [10]
    assert details.get_column(f"mismatch_invalid_native_{column}").all()
    assert details.get_column(f"mismatch_invalid_upstream_{column}").all()


@pytest.mark.parametrize("mode", ["qt", "bt_score"])
def test_invalid_score_status_rejected_in_both_modes(tmp_path: Path, table: pl.DataFrame, mode: str) -> None:
    observed = table.with_columns(CORRECTION_STATUS=pl.Series(["success", "failed", "success"]))
    report = compare(tmp_path, table, observed, mode)
    assert report["status"] == "failed"
    assert report["failure_status"] == {"upstream": 0, "native": 1, "mismatched": 1}


def test_failure_locations_checked_by_key_even_if_log_totals_match(tmp_path: Path, table: pl.DataFrame) -> None:
    log = "Number of tests with Firth correction : 2\nNumber of failed tests : (1/2)\n"
    upstream = table.with_columns(
        EXTRA=pl.Series([None, "TEST_FAIL", None]),
        BETA=pl.Series([0.03, None, 2.0]),
        SE=pl.Series([0.1, None, 0.1]),
        CHISQ=pl.Series([1.0, None, 1.0]),
        LOG10P=pl.Series([1.3, None, 1.0]),
    )
    observed = upstream.drop("EXTRA").with_columns(
        CORRECTION_METHOD=pl.Series(["score", "firth_approximate", "firth_approximate"]),
        CORRECTION_STATUS=pl.Series(["success", "failed", "success"]),
    )
    scores = table.with_columns(LOG10P=pl.Series([1.0, 2.0, 2.0]))
    matched = compare(tmp_path, upstream, observed.reverse(), "bt_firth", log, scores)
    assert matched["status"] == "passed"
    coverage = typing.cast("dict[str, dict[str, int]]", matched["coverage"])
    assert coverage["native"] == coverage["upstream"]
    assert coverage["native"] == {"tested": 3, "success": 2, "failed": 1, "excluded_from_comparison": 0}
    assert matched["failure_status"] == {"upstream": 1, "native": 1, "mismatched": 0}
    assert typing.cast("dict[str, str]", matched["firth_candidates"])["status"] == "consistent"
    retained = upstream.with_columns(table.get_column("BETA"), table.get_column("SE"))
    raw_difference = compare(tmp_path, retained, observed, "bt_firth", log, scores)
    assert raw_difference["status"] == "failed"
    assert raw_difference["gates"] == {
        "identity": "passed",
        "validity": "passed",
        "agreement": "failed",
        "decisions": "passed",
    }
    moved = observed.with_columns(CORRECTION_STATUS=pl.Series(["success", "success", "failed"]))
    report = compare(tmp_path, upstream, moved.reverse(), "bt_firth", log, scores)
    assert report["status"] == "failed"
    assert report["failure_status"] == {"upstream": 1, "native": 1, "mismatched": 2}


def test_firth_selection_uses_upstream_score_and_composite_key(tmp_path: Path, table: pl.DataFrame) -> None:
    log = "Number of tests with Firth correction : 1\nNumber of failed tests : (0/1)\n"
    scores = table.with_columns(LOG10P=pl.Series([1.30103, 1.30104, 1.30102])).reverse()
    corrected = table.with_columns(LOG10P=pl.Series([1.3, 0.8, 1.0]))
    observed = corrected.with_columns(CORRECTION_METHOD=pl.Series(["score", "firth_approximate", "score"]))
    report = compare(tmp_path, corrected, observed, "bt_firth", log, scores)
    assert report["status"] == "passed"
    candidates = typing.cast("dict[str, object]", report["firth_candidates"])
    assert candidates["ambiguous"] == 1
    assert candidates["checked"] == 2
    assert candidates["mismatched"] == 0
    moved = observed.with_columns(CORRECTION_METHOD=pl.Series(["score", "score", "firth_approximate"]))
    report = compare(tmp_path, corrected, moved, "bt_firth", log, scores)
    assert report["status"] == "failed"
    details = pl.read_csv(str(report["statistic_differences"]), separator="\t", glob=False)
    assert details.get_column("GENPOS").to_list() == [20, 30]
    assert details.get_column("mismatch_firth_candidate").all()


@pytest.mark.parametrize("alteration", ["counts", "duplicate", "allele", "nonfinite", "failed", "ambiguous"])
def test_invalid_candidate_evidence_cannot_pass(tmp_path: Path, table: pl.DataFrame, alteration: str) -> None:
    log = "Number of tests with Firth correction : 1\nNumber of failed tests : (0/1)\n"
    observed = table.with_columns(CORRECTION_METHOD=pl.Series(["score", "firth_approximate", "score"]))
    scores = {
        "counts": table.with_columns(N=pl.col("N") - 1),
        "duplicate": pl.concat([table.head(2), table.head(1)]),
        "allele": table.with_columns(ALLELE1=pl.col("ALLELE0")),
        "nonfinite": table.with_columns(LOG10P=pl.lit(np.nan)),
        "failed": table.with_columns(EXTRA=pl.lit("TEST_FAIL")),
        "ambiguous": table.with_columns(LOG10P=pl.lit(1.30103)),
    }[alteration]
    report = compare(tmp_path, table, observed, "bt_firth", log, scores)
    assert report["status"] == "failed"
    assert typing.cast("dict[str, str]", report["firth_candidates"])["status"] == "failed"


def test_native_row_count_alone_cannot_qualify_an_incomplete_run(tmp_path: Path, table: pl.DataFrame) -> None:
    """Require completion and file bindings even when the Parquet row count is correct."""
    parts = tmp_path / "trait.run" / "parts"
    parts.mkdir(parents=True)
    table.write_parquet(parts / "part0.parquet")
    cell = matrix.Cell(
        mode=tooling.benchmark.regenie_step2.AssociationMode.QUANTITATIVE,
        implementation=matrix.Implementation.CPU,
        command=[],
        output_root=tmp_path,
    )
    with pytest.raises(ValueError, match="manifest count"):
        matrix.inspect_output(cell, "trait", table.height)
    assert not cell.native_output_sha256


@pytest.mark.parametrize(("sample", "prefix"), [(True, "ID_1 ID_2"), (False, "FID IID")])
def test_upstream_identifiers_must_occupy_the_first_two_columns(tmp_path: Path, *, sample: bool, prefix: str) -> None:
    table = tmp_path / "input.tsv"
    table.write_text(f"{prefix} value\n")
    matrix.require_identifier_prefix(table, sample=sample)
    table.write_text(f"value {prefix}\n")
    with pytest.raises(ValueError, match="must start with"):
        matrix.require_identifier_prefix(table, sample=sample)
