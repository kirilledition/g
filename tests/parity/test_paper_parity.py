"""Benchmark comparisons detect cohort, orientation and statistical discrepancies."""

import json
import math
import sqlite3
import typing
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import tooling.benchmark.paper_parity as comparison
import tooling.benchmark.paper_storage as storage


@pytest.fixture(autouse=True)
def small_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage, "BATCH_SIZE", 1)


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
    *,
    native_scores: pl.DataFrame | None = None,
    firth_p_threshold: float = 0.05,
    strict: bool = False,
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
    native_score_root = None
    if native_scores is not None:
        native_score_root = tmp_path / "score"
        directory = native_score_root / "trait.run" / "parts"
        directory.mkdir(parents=True, exist_ok=True)
        native_scores.write_parquet(directory / "part0.parquet")
    return compare_saved(
        tmp_path,
        mode,
        scores=tmp_path / "scores.regenie" if scores is not None else None,
        native_score_root=native_score_root,
        firth_p_threshold=firth_p_threshold,
        strict=strict,
    )


def run_saved(
    tmp_path: Path,
    scratch: Path | None,
    mode: str = "qt",
    *,
    scores: Path | None = None,
    native_score_root: Path | None = None,
    firth_p_threshold: float = 0.05,
    strict: bool = False,
) -> dict[str, object]:
    output = tmp_path / "native"
    for path in output.glob("parity-*.tsv"):
        path.unlink()
    return comparison.compare_outputs(
        upstream_table=tmp_path / "upstream.regenie",
        upstream_log=tmp_path / "upstream.log",
        native_output_root=output,
        mode=mode,
        upstream_score_table=scores,
        native_score_root=native_score_root,
        firth_p_threshold=firth_p_threshold,
        strict=strict,
        parity_scratch=scratch,
    )


def compare_saved(
    tmp_path: Path,
    mode: str,
    *,
    scores: Path | None = None,
    native_score_root: Path | None = None,
    firth_p_threshold: float = 0.05,
    strict: bool = False,
) -> dict[str, object]:
    """Compare both backends on identical input paths, including hashes and ordered TSV bytes."""
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    marker = scratch / "keep"
    marker.write_bytes(b"unrelated")

    def evidence() -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in (tmp_path / "native").glob("parity-*.tsv")}

    def run(directory: Path | None) -> dict[str, object]:
        return run_saved(
            tmp_path,
            directory,
            mode,
            scores=scores,
            native_score_root=native_score_root,
            firth_p_threshold=firth_p_threshold,
            strict=strict,
        )

    memory = run(None)
    expected = json.dumps(memory, sort_keys=True, allow_nan=False)
    expected_files = evidence()
    report = run(scratch)
    assert list(scratch.iterdir()) == [marker]
    assert marker.read_bytes() == b"unrelated"
    assert json.dumps(report, sort_keys=True, allow_nan=False) == expected
    assert evidence() == expected_files
    return report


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
    pl.read_parquet(parts / "part0.parquet").head(1).write_parquet(parts / "part1.parquet")
    report = compare_saved(tmp_path, "qt", strict=True)
    assert report["status"] == "failed"
    assert typing.cast("dict[str, int]", report["rows"])["native_duplicate_keys"] == 1


def test_split_parts_with_empty_middle_and_late_invalid_key(tmp_path: Path, table: pl.DataFrame) -> None:
    assert compare(tmp_path, table, table)["status"] == "passed"
    parts = tmp_path / "native" / "trait.run" / "parts"
    original = pl.read_parquet(parts / "part0.parquet")
    original.tail(1).write_parquet(parts / "part0.parquet")
    original.clear().write_parquet(parts / "part1.parquet")
    original.head(2).reverse().write_parquet(parts / "part2.parquet")
    passed = compare_saved(tmp_path, "qt", strict=True)
    assert passed["status"] == "passed"
    assert len(typing.cast("dict[str, str]", passed["output_sha256"])) == 5
    original.head(1).with_columns(ID=pl.lit(None, dtype=pl.String)).write_parquet(parts / "part3.parquet")
    failed = compare_saved(tmp_path, "qt", strict=True)
    assert failed["status"] == "failed"
    assert typing.cast("dict[str, int]", failed["rows"])["native_only"] == 1
    assert "decision_table" not in failed


def test_empty_tables_stop_before_statistics(tmp_path: Path, table: pl.DataFrame) -> None:
    report = compare(tmp_path, table.clear(), table.clear(), strict=True)
    assert report["status"] == "failed"
    assert report["issues"] == ["Empty association table"]
    assert report["statistics"] == {}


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


def test_equal_nonfinite_masks_fail_without_fabricating_zero_error(tmp_path: Path, table: pl.DataFrame) -> None:
    table = table.with_columns(SE=pl.Series([np.nan, np.inf, -np.inf]))
    report = compare(tmp_path, table, table)
    assert report["status"] == "failed"
    assert "No finite pairs for SE" in typing.cast("list[str]", report["issues"])
    statistics = typing.cast("dict[str, comparison.StatisticSummary]", report["statistics"])
    assert statistics["SE"]["max_abs_error"] is None
    assert statistics["SE"]["finite_pairs"] == 0
    json.dumps(report, allow_nan=False)


def test_global_quantiles_and_late_flags_preserve_float_types(
    tmp_path: Path, table: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(storage, "BATCH_SIZE", 2)
    reference = (
        pl.concat([table] * 4)
        .head(10)
        .with_columns(
            GENPOS=pl.int_range(1, 11),
            BETA=pl.Series([-0.0, 0.0, None, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            INFO=pl.Series([0.99, 1.0, np.nan, None, np.inf, -np.inf, 1.0, 1.0, 1.0, 1.0]),
        )
    )
    observed = reference.with_columns(
        pl.col("INFO", "SE", "A1FREQ").cast(pl.Float32),
        BETA=pl.Series([-0.0, 0.0, np.nan, None, 1.25, 2.5, 4.5, 8.0, 10.0, 32.0], dtype=pl.Float32),
        N=pl.when(pl.col("GENPOS") == 9).then(0).otherwise(pl.col("N")),
        LOG10P=pl.when(pl.col("GENPOS") == 10).then(7.31).otherwise(pl.col("LOG10P")),
    )
    report = compare(tmp_path, reference, observed.reverse(), strict=True)
    assert report["status"] == "failed"
    statistics = typing.cast("dict[str, comparison.StatisticSummary]", report["statistics"])
    beta = statistics["BETA"]
    assert beta["finite_pairs"] == 8
    assert beta["median_abs_error"] == 3.5
    assert beta["p99_abs_error"] == np.quantile([0.0, 0.0, 1.25, 2.5, 4.5, 8.0, 10.0, 32.0], 0.99)
    assert report["sign_mismatches"] == 6
    assert report["significance_mismatches"] == {"0.05": 1, "5e-08": 1}
    details = pl.read_csv(str(report["statistic_differences"]), separator="\t")
    assert details.get_column("GENPOS").to_list() == list(range(3, 11))
    assert details.get_column("mismatch_sample_count").to_list() == [False] * 6 + [True, False]
    assert details.get_column("mismatch_significance_5e-08").to_list() == [False] * 7 + [True]
    decisions = pl.read_csv(str(report["decision_table"]), separator="\t")
    assert np.signbit(decisions.get_column("BETA_native").to_numpy()[:2]).tolist() == [True, False]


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
    details = pl.read_csv(str(report["statistic_differences"]), separator="\t")
    assert details.get_column("GENPOS").to_list() == [10]
    assert details.get_column(f"mismatch_invalid_native_{column}").all()
    assert details.get_column(f"mismatch_invalid_upstream_{column}").all()


@pytest.mark.parametrize("mode", ["qt", "bt_score"])
def test_invalid_score_status_rejected_in_both_modes(tmp_path: Path, table: pl.DataFrame, mode: str) -> None:
    observed = table.with_columns(CORRECTION_STATUS=pl.Series(["success", "failed", "success"]))
    report = compare(tmp_path, table, observed, mode)
    assert report["status"] == "failed"
    assert report["failure_status"] == {"upstream": 0, "native": 1, "mismatched": 1}


def test_late_identity_and_correction_errors_keep_both_diagnostics(tmp_path: Path, table: pl.DataFrame) -> None:
    reference = pl.concat([table, table.head(1).with_columns(TEST=pl.lit("DOM"))])
    observed = table.with_columns(CORRECTION_STATUS=pl.Series(["success", "success", None]))
    report = compare(tmp_path, reference, observed, "bt_score", strict=True)
    assert report["status"] == "failed"
    assert typing.cast("dict[str, int]", report["rows"])["upstream_duplicate_keys"] == 1
    assert report["issues"] == [
        "Invalid correction method/status",
        "Upstream table contains tests other than ADD",
        "Composite variant keys differ, including multiplicity or allele orientation",
    ]
    assert report["gates"] == {
        "identity": "failed",
        "validity": "not_evaluated",
        "agreement": "not_evaluated",
        "decisions": "failed",
    }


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
    matched = compare(tmp_path, upstream, observed.reverse(), "bt_firth", log)
    assert matched["status"] == "passed"
    coverage = typing.cast("dict[str, dict[str, int]]", matched["coverage"])
    assert coverage["native"] == coverage["upstream"]
    assert coverage["native"] == {"tested": 3, "success": 2, "failed": 1, "excluded_from_comparison": 0}
    assert matched["failure_status"] == {"upstream": 1, "native": 1, "mismatched": 0}
    assert typing.cast("dict[str, str]", matched["firth_candidates"])["status"] == "not_checked"
    scores = table.with_columns(LOG10P=pl.Series([1.3, 7.2, 2.0]))
    native_scores = scores.drop("TEST").with_columns(
        CORRECTION_METHOD=pl.lit("score"), CORRECTION_STATUS=pl.lit("success")
    )
    strict = compare(
        tmp_path, upstream, observed.reverse(), "bt_firth", log, scores, native_scores=native_scores, strict=True
    )
    assert strict["status"] == "passed"
    decisions = pl.read_csv(str(strict["decision_table"]), separator="\t")
    assert decisions.get_column("native_candidate").to_list() == [False, True, True]
    assert decisions.get_column("native_significant_0.05").to_list() == [False, None, False]
    assert typing.cast("dict[str, comparison.StatisticSummary]", strict["statistics"])["BETA"]["finite_pairs"] == 2
    retained = upstream.with_columns(table.get_column("BETA"), table.get_column("SE"))
    raw_difference = compare(tmp_path, retained, observed, "bt_firth", log)
    assert raw_difference["status"] == "failed"
    assert raw_difference["gates"] == {
        "identity": "passed",
        "validity": "passed",
        "agreement": "failed",
        "decisions": "passed",
    }
    moved = observed.with_columns(CORRECTION_STATUS=pl.Series(["success", "success", "failed"]))
    report = compare(tmp_path, upstream, moved.reverse(), "bt_firth", log)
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
    details = pl.read_csv(str(report["statistic_differences"]), separator="\t")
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


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("ID", None, "REGENIE score-only results contain null variant keys"),
        ("N", None, "Score-only and Firth sample counts differ"),
        ("LOG10P", -0.1, "Score-only LOG10P must be finite and nonnegative"),
        ("EXTRA", "CONVERGED;TEST_FAIL", "Score-only evidence contains failed tests"),
        ("TEST", "DOM", "Score-only evidence must contain only ADD tests"),
    ],
)
def test_late_invalid_score_discards_all_candidate_flags(
    tmp_path: Path, table: pl.DataFrame, column: str, value: str | float | None, reason: str
) -> None:
    log = "Number of tests with Firth correction : 1\nNumber of failed tests : (0/1)\n"
    observed = table.with_columns(CORRECTION_METHOD=pl.Series(["firth_approximate", "score", "score"]))
    scores = table.with_columns(EXTRA=pl.lit(None, dtype=pl.String)).with_columns(
        pl.when(pl.col("GENPOS") == 30).then(pl.lit(value)).otherwise(pl.col(column)).alias(column)
    )
    report = compare(tmp_path, table, observed, "bt_firth", log, scores, strict=True)
    assert report["status"] == "failed"
    assert report["firth_candidates"] == {"status": "failed", "reason": reason}
    assert report["issues"] == [reason]
    assert "statistic_differences" not in report
    decisions = pl.read_csv(str(report["decision_table"]), separator="\t")
    assert decisions.height == 3
    assert {"upstream_candidate", "candidate_mismatch", "score_count"}.isdisjoint(decisions.columns)


def test_strict_firth_requires_unambiguous_matched_scores(tmp_path: Path, table: pl.DataFrame) -> None:
    log = "Number of tests with Firth correction : 1\nNumber of failed tests : (0/1)\n"
    observed = table.with_columns(CORRECTION_METHOD=pl.Series(["score", "firth_approximate", "score"]))
    missing = compare(tmp_path, table, observed, "bt_firth", log, strict=True)
    assert missing["status"] == "failed"
    assert typing.cast("dict[str, str]", missing["gates"])["decisions"] == "failed"
    rounded = table.with_columns(LOG10P=pl.Series([1.30103, 7.2, 1.0]))
    ambiguous = compare(tmp_path, table, observed, "bt_firth", log, rounded, strict=True)
    assert ambiguous["status"] == "failed"
    assert typing.cast("dict[str, str]", ambiguous["firth_candidates"])["status"] == "failed"
    decisions = pl.read_csv(str(ambiguous["decision_table"]), separator="\t")
    assert decisions.get_column("ambiguous_candidate").to_list() == [True, False, False]
    assert decisions.get_column("upstream_candidate").to_list() == [None, True, False]
    late = table.with_columns(LOG10P=pl.Series([1.3, 7.2, 1.30103]))
    unresolved = compare(tmp_path, table, observed, "bt_firth", log, late, strict=True)
    assert unresolved["status"] == "failed"
    assert unresolved["issues"] == ["Unresolved Firth membership from rounded score: 1 rows"]
    decisions = pl.read_csv(str(unresolved["decision_table"]), separator="\t")
    assert decisions.get_column("upstream_candidate").to_list() == [False, True, None]
    complete = compare(tmp_path, table, observed.reverse(), "bt_firth", log, table, strict=True)
    assert complete["status"] == "passed"
    assert complete["native_firth_candidates"] == {"status": "not_checked", "reason": "No native score-only table"}
    assert len(typing.cast("dict[str, str]", complete["output_sha256"])) == 4


def test_strict_decisions_retain_both_sides_and_separate_information(tmp_path: Path, table: pl.DataFrame) -> None:
    reference = table.with_columns(INFO=pl.lit(1.0))
    observed = reference.with_columns(INFO=pl.Series([1.0, 0.8, 0.9]))
    report = compare(tmp_path, reference, observed.reverse(), strict=True)
    assert report["status"] == "passed"
    assert typing.cast("dict[str, object]", report["info"])["above_1e-6"] == 2
    decisions = pl.read_csv(str(report["decision_table"]), separator="\t", schema_overrides={"ID": pl.String})
    assert decisions.get_column("ID").to_list() == ["001", "002", "002"]
    assert decisions.get_column("INFO_native").to_list() == [1.0, 0.8, 0.9]
    assert decisions.get_column("N_native").to_list() == [100, 99, 100]
    assert decisions.get_column("native_sign").to_list() == [1, -1, 1]
    assert decisions.get_column("upstream_significant_0.05").to_list() == [False, True, False]
    changed = observed.with_columns(LOG10P=pl.Series([1.30103, 7.31, 1.0]))
    failed = compare(tmp_path, reference, changed, strict=True)
    assert failed["status"] == "failed"
    assert typing.cast("dict[str, object]", failed["significance_decisions"])["5e-08"] == {
        "upstream": 0,
        "native": 1,
        "ambiguous_upstream": 0,
        "mismatched": 1,
    }
    assert pl.read_csv(str(failed["decision_table"]), separator="\t").height == 3


def test_strict_table_compares_stored_values_to_unrounded_significance_boundaries(
    tmp_path: Path, table: pl.DataFrame
) -> None:
    reference = table.with_columns(LOG10P=pl.Series([1.30103, 7.30103, 1.0]))
    observed = reference.with_columns(pl.col("LOG10P").cast(pl.Float32))
    report = compare(tmp_path, reference, observed.reverse(), strict=True)
    assert report["status"] == "passed"
    decisions = pl.read_csv(str(report["decision_table"]), separator="\t")
    totals = typing.cast("dict[str, dict[str, int]]", report["significance_decisions"])
    for threshold, expected in (("0.05", [True, True, False]), ("5e-08", [False, True, False])):
        for side in ("upstream", "native"):
            assert totals[threshold][side] == sum(expected)
            assert decisions.get_column(f"{side}_significant_{threshold}").to_list() == expected


@pytest.mark.parametrize("threshold", [0.05, 5e-8])
def test_quantitative_decisions_distinguish_adjacent_float64_values(
    tmp_path: Path, table: pl.DataFrame, threshold: float
) -> None:
    """Preserve distinct decisions for three values that round to the same float32."""
    boundary = -math.log10(threshold)
    values = [math.nextafter(boundary, -math.inf), boundary, math.nextafter(boundary, math.inf)]
    assert len(set(np.asarray(values, dtype=np.float32))) == 1
    reference = table.with_columns(LOG10P=pl.Series(values, dtype=pl.Float64))
    report = compare(tmp_path, reference, reference.reverse(), strict=True)
    assert report["status"] == "passed"
    totals = typing.cast("dict[str, dict[str, int]]", report["significance_decisions"])
    assert totals[str(threshold)] == {"upstream": 1, "native": 1, "ambiguous_upstream": 3, "mismatched": 0}
    decisions = pl.read_csv(str(report["decision_table"]), separator="\t")
    assert decisions.get_column("LOG10P_native").to_list() == values
    assert decisions.get_column(f"native_significant_{threshold}").to_list() == [False, False, True]


def test_nonfinite_log10p_never_counts_as_significant(tmp_path: Path, table: pl.DataFrame) -> None:
    reference = pl.concat([table] * 2).with_columns(
        GENPOS=pl.int_range(1, 7),
        LOG10P=pl.Series([1.0, np.inf, 8.0, None, np.nan, 8.0]),
    )
    observed = reference.with_columns(LOG10P=pl.Series([np.inf, 8.0, -np.inf, None, np.nan, 8.0], dtype=pl.Float32))
    report = compare(tmp_path, reference, observed.reverse(), strict=True)
    assert report["status"] == "failed"
    assert typing.cast("dict[str, str]", report["gates"])["validity"] == "failed"
    decisions = pl.read_csv(str(report["decision_table"]), separator="\t")
    totals = typing.cast("dict[str, dict[str, int]]", report["significance_decisions"])
    for threshold in ("0.05", "5e-08"):
        assert totals[threshold] == {"upstream": 2, "native": 2, "ambiguous_upstream": 0, "mismatched": 2}
        upstream = decisions.get_column(f"upstream_significant_{threshold}")
        native = decisions.get_column(f"native_significant_{threshold}")
        assert upstream.to_list() == [False, None, True, None, None, True]
        assert native.to_list() == [None, True, None, None, None, True]


def test_information_selection_accounts_for_every_key_independently(tmp_path: Path, table: pl.DataFrame) -> None:
    reference = (
        pl.concat([table] * 3)
        .head(8)
        .with_columns(
            GENPOS=pl.int_range(1, 9),
            INFO=pl.Series([0.8, None, 0.9, 0.5, 0.99, np.inf, np.nan, -np.inf]),
        )
    )
    observed = reference.with_columns(
        INFO=pl.Series([0.9, 0.8, 0.7, 0.9, None, 1.0, np.nan, -np.inf], dtype=pl.Float32)
    )
    report = compare(tmp_path, reference, observed.reverse(), strict=True)
    assert report["status"] == "passed"
    information = typing.cast("dict[str, object]", report["info"])
    assert information["finite_pairs"] == 3
    assert information["selection"] == {
        "0.8": {"both": 1, "upstream_only": 2, "native_only": 3, "neither": 2, "upstream_at_cutoff": 1},
        "0.9": {"both": 0, "upstream_only": 2, "native_only": 1, "neither": 5, "upstream_at_cutoff": 1},
    }
    decisions = pl.read_csv(str(report["decision_table"]), separator="\t")
    assert decisions.height == 8
    for field, expected in (
        ("upstream_info_ge_0.8", [1, 3, 5]),
        ("native_info_ge_0.8", [1, 2, 4, 6]),
        ("upstream_info_ge_0.9", [3, 5]),
        ("native_info_ge_0.9", [6]),
    ):
        assert decisions.get_column(field).null_count() == 0
        assert decisions.filter(pl.col(field)).get_column("GENPOS").to_list() == expected
    assert compare(tmp_path, reference, observed)["info"] == information


def test_information_does_not_hide_disagreement_outside_selection(tmp_path: Path, table: pl.DataFrame) -> None:
    reference = table.with_columns(INFO=pl.lit(0.1))
    observed = reference.with_columns(BETA=-pl.col("BETA"))
    report = compare(tmp_path, reference, observed, strict=True)
    assert report["status"] == "failed"
    assert report["sign_mismatches"] == 3
    assert pl.read_csv(str(report["decision_table"]), separator="\t").height == 3


def test_missing_information_has_no_selection_flags(tmp_path: Path, table: pl.DataFrame) -> None:
    measured = table.with_columns(INFO=pl.lit(1.0))
    for reference, observed in ((table, measured), (measured, table)):
        report = compare(tmp_path, reference, observed, strict=True)
        assert report["status"] == "passed"
        assert report["info"] == {"status": "unavailable"}
        decisions = pl.read_csv(str(report["decision_table"]), separator="\t")
        assert not any("_info_ge_" in column for column in decisions.columns)


def test_scratch_requires_existing_directory(tmp_path: Path, table: pl.DataFrame) -> None:
    assert compare(tmp_path, table, table)["status"] == "passed"
    missing = tmp_path / "missing"
    regular_file = tmp_path / "not-a-directory"
    regular_file.write_bytes(b"keep")
    for invalid in (missing, regular_file):
        with pytest.raises(ValueError, match=invalid.name):
            run_saved(tmp_path, invalid)
    assert not missing.exists()
    assert regular_file.read_bytes() == b"keep"


def test_scratch_database_cleaned_after_write_error(
    tmp_path: Path, table: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert compare(tmp_path, table, table)["status"] == "passed"
    scratch = tmp_path / "scratch"
    append = storage.DiskTable.append

    def interrupt_write(index: storage.DiskTable, frame: pl.DataFrame) -> None:
        append(index, frame)
        database = Path(index.connection.execute("PRAGMA database_list").fetchone()[2])
        assert database.is_file()
        assert database.parent.parent == scratch.resolve()
        raise sqlite3.OperationalError("interrupted parity write")

    monkeypatch.setattr(storage.DiskTable, "append", interrupt_write)
    with pytest.raises(ValueError, match="interrupted parity write"):
        run_saved(tmp_path, scratch)
    assert list(scratch.iterdir()) == [scratch / "keep"]
    assert (scratch / "keep").read_bytes() == b"unrelated"


@pytest.mark.parametrize("threshold", [0.05, 5e-8])
def test_native_firth_membership_requires_exact_score_on_each_key(
    tmp_path: Path, table: pl.DataFrame, threshold: float
) -> None:
    """Swapping selections preserves counts and upstream parity but breaks the native pair."""
    log = "Number of tests with Firth correction : 1\nNumber of failed tests : (0/1)\n"
    boundary = -math.log10(threshold)
    values = [math.nextafter(boundary, -math.inf), boundary, math.nextafter(boundary, math.inf)]
    assert len(set(np.asarray(values, dtype=np.float32))) == 1
    observed = table.with_columns(CORRECTION_METHOD=pl.Series(["score", "score", "firth_approximate"]))
    scores = table.drop("TEST").with_columns(
        LOG10P=pl.Series(values), CORRECTION_METHOD=pl.lit("score"), CORRECTION_STATUS=pl.lit("success")
    )
    reference = table.with_columns(LOG10P=pl.Series([boundary - 0.01, boundary - 0.02, boundary + 0.01]))

    def compare_pair(native_scores: pl.DataFrame, upstream_scores: pl.DataFrame) -> dict[str, object]:
        return compare(
            tmp_path,
            table,
            observed.reverse(),
            "bt_firth",
            log,
            upstream_scores,
            native_scores=native_scores.reverse(),
            firth_p_threshold=threshold,
            strict=True,
        )

    passed = compare_pair(scores, reference)
    assert passed["status"] == "passed"
    assert passed["native_firth_candidates"] == {
        "status": "consistent",
        "p_threshold": threshold,
        "checked": 3,
        "mismatched": 0,
    }
    hashes = typing.cast("dict[str, str]", passed["output_sha256"])
    assert str(tmp_path / "score/trait.run/parts/part0.parquet") in hashes
    decisions = pl.read_csv(str(passed["decision_table"]), separator="\t")
    assert decisions.get_column("native_score_log10p").to_list() == values
    assert decisions.get_column("native_candidate").to_list() == [False, False, True]
    assert decisions.get_column("native_candidate_mismatch").to_list() == [False] * 3
    swapped = scores.with_columns(LOG10P=pl.Series([values[0], values[2], values[1]]))
    failed = compare_pair(swapped, reference)
    assert failed["status"] == "failed"
    assert failed["issues"] == ["native_firth_candidate: 2 rows"]
    assert typing.cast("dict[str, object]", failed["native_firth_candidates"])["mismatched"] == 2
    assert typing.cast("dict[str, object]", failed["firth_candidates"])["status"] == "consistent"
    details = pl.read_csv(str(failed["statistic_differences"]), separator="\t")
    assert details.get_column("GENPOS").to_list() == [20, 30]
    assert details.get_column("mismatch_native_firth_candidate").all()
    ambiguous = compare_pair(scores, reference.with_columns(LOG10P=pl.Series(values)))
    assert ambiguous["status"] == "failed"
    assert ambiguous["native_firth_candidates"] == passed["native_firth_candidates"]
    assert typing.cast("dict[str, object]", ambiguous["firth_candidates"])["ambiguous"] == 3


@pytest.mark.parametrize(
    "alteration",
    [
        "Float32 LOG10P",
        "Float32 CHISQ",
        "omit",
        "duplicate",
        "reverse",
        "N",
        "method",
        "failed",
        "null",
        "unknown",
        "NaN",
        "inf",
        "negative",
        "missing",
    ],
)
def test_native_firth_rejects_incomplete_or_invalid_score_evidence(
    tmp_path: Path, table: pl.DataFrame, alteration: str
) -> None:
    log = "Number of tests with Firth correction : 1\nNumber of failed tests : (0/1)\n"
    observed = table.with_columns(CORRECTION_METHOD=pl.Series(["score", "firth_approximate", "score"]))
    scores = table.drop("TEST").with_columns(CORRECTION_METHOD=pl.lit("score"), CORRECTION_STATUS=pl.lit("success"))
    if alteration.startswith("Float32"):
        scores = scores.with_columns(pl.col(alteration.split()[1]).cast(pl.Float32))
    elif alteration == "omit":
        scores = scores.head(2)
    elif alteration == "duplicate":
        scores = pl.concat([scores.head(2), scores.slice(1, 1)])
    elif alteration == "reverse":
        scores = scores.with_columns(ALLELE0=pl.col("ALLELE1"), ALLELE1=pl.col("ALLELE0"))
    elif alteration == "N":
        scores = scores.with_columns(N=pl.Series([100, 99, 101]))
    elif alteration == "method":
        scores = scores.with_columns(CORRECTION_METHOD=pl.Series(["score", "score", "firth_approximate"]))
    elif alteration in {"failed", "null", "unknown"}:
        scores = scores.with_columns(
            CORRECTION_STATUS=pl.Series(["success", "success", None if alteration == "null" else alteration])
        )
    else:
        value = {"missing": None, "inf": math.inf, "negative": -1.0, "NaN": math.nan}[alteration]
        scores = scores.with_columns(LOG10P=pl.Series([1.3, 7.2, value]))
    report = compare(tmp_path, table, observed, "bt_firth", log, table, native_scores=scores, strict=True)
    assert report["status"] == "failed"
    assert typing.cast("dict[str, object]", report["native_firth_candidates"])["status"] == "failed"
    assert typing.cast("dict[str, object]", report["firth_candidates"])["status"] == "consistent"
    decisions = pl.read_csv(str(report["decision_table"]), separator="\t")
    assert "native_candidate" not in decisions.columns
    assert decisions.get_column("upstream_candidate").to_list() == [False, True, False]


@pytest.mark.parametrize("status", ["failed", "unknown", None])
def test_failed_or_invalid_tests_cannot_be_significant(tmp_path: Path, table: pl.DataFrame, status: str | None) -> None:
    """Reject invalid inputs while preserving counts and details of the eligible population."""
    log = "Number of tests with Firth correction : 1\nNumber of failed tests : (1/1)\n"
    reference = table.with_columns(LOG10P=pl.Series([1.0, 8.0, 8.0]), EXTRA=pl.Series([None, None, "TEST_FAIL"]))
    observed = reference.drop("EXTRA").with_columns(
        CORRECTION_METHOD=pl.Series(["score", "score", "firth_approximate"]),
        CORRECTION_STATUS=pl.Series(["success", "success", status]),
    )
    scores = table.with_columns(LOG10P=pl.Series([1.0, 1.0, 8.0]))
    report = compare(tmp_path, reference, observed, "bt_firth", log, scores, strict=True)
    assert report["status"] == "failed"
    assert typing.cast("dict[str, str]", report["gates"])["validity"] == "failed"
    totals = typing.cast("dict[str, dict[str, int]]", report["significance_decisions"])
    decisions = pl.read_csv(str(report["decision_table"]), separator="\t")
    for threshold in ("0.05", "5e-08"):
        assert totals[threshold] == {"upstream": 1, "native": 1, "ambiguous_upstream": 0, "mismatched": 0}
        for source in ("native", "upstream"):
            assert decisions.get_column(f"{source}_significant_{threshold}").to_list() == [False, True, None]
