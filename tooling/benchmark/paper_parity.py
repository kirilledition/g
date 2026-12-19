"""Compare single-phenotype paper benchmark outputs with the upstream Step 2 oracle."""

from __future__ import annotations

import dataclasses
import math
import typing

import numpy as np
import polars as pl

import tests.parity.harness as parity

if typing.TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt

WORKFLOWS = {
    "qt": "quantitative_single_bgen_loco",
    "bt_score": "binary_score_only",
    "bt_firth": "binary_approximate_firth",
}


class StatisticSummary(typing.TypedDict):
    """Error distribution and threshold counts for one aligned statistic."""

    finite_pairs: int
    median_abs_error: float | None
    p99_abs_error: float | None
    max_abs_error: float | None
    exclusive_absolute_tolerance: float
    outside_tolerance: int
    nonfinite_masks: dict[str, dict[str, int]]


def measure_column(
    observed: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    tolerance: float,
) -> StatisticSummary:
    """Summarize finite differences and distinguish NaN and both signs of infinity."""
    finite = np.isfinite(observed) & np.isfinite(reference)
    differences = np.abs(observed[finite] - reference[finite])
    return {
        "finite_pairs": int(differences.size),
        "median_abs_error": float(np.median(differences)) if differences.size else None,
        "p99_abs_error": float(np.quantile(differences, 0.99)) if differences.size else None,
        "max_abs_error": float(np.max(differences)) if differences.size else None,
        "exclusive_absolute_tolerance": tolerance,
        "outside_tolerance": int(np.count_nonzero(differences >= tolerance)),
        "nonfinite_masks": parity.nonfinite_counts(observed, reference),
    }


def key_audit(reference: pl.DataFrame, observed: pl.DataFrame) -> pl.DataFrame:
    """Find missing or duplicated full variant keys before joining statistics."""
    keys = list(parity.VARIANT_KEY_COLUMNS)
    return (
        reference.group_by(keys)
        .len(name="upstream_count")
        .join(observed.group_by(keys).len(name="native_count"), on=keys, how="full", coalesce=True)
        .with_columns(pl.col("upstream_count", "native_count").fill_null(0))
        .filter((pl.col("upstream_count") != 1) | (pl.col("native_count") != 1))
        .sort(keys)
    )


def compare_corrections(mode: str, observed: pl.DataFrame, log_path: Path, issues: list[str]) -> dict[str, object]:
    """Compare native method/status counts with the upstream Firth log summary."""
    reference = parity.parse_regenie_correction_summary(log_path)
    if (mode == "bt_firth") != (reference is not None):
        issues.append("Upstream Firth log summary inconsistent with the requested mode")
    method = observed.get_column("CORRECTION_METHOD")
    status = observed.get_column("CORRECTION_STATUS")
    firth = method == "firth_approximate"
    invalid = (~method.is_in(["score", "firth_approximate"])) | (~status.is_in(["failed", "success"]))
    if (invalid.fill_null(value=True) | ((~firth) & (status == "failed"))).any():
        issues.append("Invalid correction method/status")
    native = parity.RegenieCorrectionSummary(
        correction_count=int(firth.sum()),
        correction_failure_count=int((firth & (status == "failed")).sum()),
    )
    if native != (reference or parity.RegenieCorrectionSummary(0, 0)):
        issues.append("Firth correction/failure totals differ")
    return {"upstream": dataclasses.asdict(reference) if reference else None, "native": dataclasses.asdict(native)}


def compare_frames(
    reference: pl.DataFrame,
    observed: pl.DataFrame,
    *,
    mode: str,
    upstream_log: Path,
    native_output_root: Path,
    upstream_scores: pl.DataFrame | None = None,
    strict: bool = False,
) -> dict[str, object]:
    """Audit identity and sample counts, then measure statistics on a single full-key join."""
    workflow = parity.load_golden_metadata().workflow_by_identifier(WORKFLOWS[mode])
    keys = list(parity.VARIANT_KEY_COLUMNS)
    reference = parity.cast_variant_key_columns(reference)
    observed = parity.cast_variant_key_columns(observed)
    issues: list[str] = []
    differences = key_audit(reference, observed)
    counts = {
        "upstream": reference.height,
        "native": observed.height,
        "upstream_only": differences.filter(pl.col("native_count") == 0).height,
        "native_only": differences.filter(pl.col("upstream_count") == 0).height,
        "upstream_duplicate_keys": differences.filter(pl.col("upstream_count") > 1).height,
        "native_duplicate_keys": differences.filter(pl.col("native_count") > 1).height,
    }
    corrections = compare_corrections(mode, observed, upstream_log, issues)
    gates = {
        "identity": "passed",
        "validity": "not_evaluated",
        "agreement": "not_evaluated",
        "decisions": "failed" if issues else "not_evaluated",
    }
    upstream_failure = parity.upstream_failure_mask(reference)
    status = observed.get_column("CORRECTION_STATUS")
    checks: dict[str, object] = {
        "strict": strict,
        "rows": counts,
        "issues": issues,
        "statistics": {},
        "corrections": corrections,
        "gates": gates,
        "coverage": {
            "upstream": {
                "tested": reference.height,
                "success": int((~upstream_failure).sum()),
                "failed": int(upstream_failure.sum()),
                "excluded_from_comparison": 0,
            },
            "native": {
                "tested": observed.height,
                "success": int((status == "success").sum()),
                "failed": int((status == "failed").sum()),
                "excluded_from_comparison": 0,
            },
        },
    }
    if reference.height == 0 or observed.height == 0:
        gates["identity"] = "failed"
        issues.append("Empty association table")
    if reference.get_column("TEST").null_count() or (reference.get_column("TEST") != "ADD").any():
        gates["identity"] = "failed"
        issues.append("Upstream table contains tests other than ADD")
    if differences.height:
        gates["identity"] = "failed"
        path = native_output_root / "parity-key-differences.tsv"
        differences.write_csv(path, separator="\t")
        checks["key_differences"] = str(path)
        # Match reversed tuples only among one-sided keys. Repeated IDs and positions are valid.
        upstream_only = differences.filter(pl.col("native_count") == 0).select(*keys)
        native_only = differences.filter(pl.col("upstream_count") == 0).select(*keys)
        reversed_keys = native_only.rename({"ALLELE0": "ALLELE1", "ALLELE1": "ALLELE0"})
        counts["reversed_allele_pairs"] = upstream_only.join(reversed_keys, on=keys, how="semi").height
        issues.append("Composite variant keys differ, including multiplicity or allele orientation")
    if differences.height or not reference.height:
        checks["status"] = "failed"
        return checks

    statistics = [tolerance.baseline_column for tolerance in workflow.tolerances]
    columns = ["N", *statistics]
    has_information = "INFO" in reference.columns and "INFO" in observed.columns
    if has_information:
        columns.append("INFO")
    extra = pl.col("EXTRA") if "EXTRA" in reference.columns else pl.lit(None, dtype=pl.String).alias("EXTRA")
    aligned = reference.select(*keys, *columns, upstream_failure, extra).join(
        observed.select(*keys, *columns, "CORRECTION_METHOD", "CORRECTION_STATUS"),
        on=keys,
        how="inner",
        suffix="_native",
        validate="1:1",
    )
    discrepancy_flags: dict[str, npt.NDArray[np.bool_]] = {}
    for gate, outcome in gates.items():
        if outcome == "not_evaluated":
            gates[gate] = "passed"

    def flag(gate: str, reason: str, mask: npt.NDArray[np.bool_]) -> None:
        if mask.any():
            gates[gate] = "failed"
            discrepancy_flags[f"mismatch_{reason}"] = mask
            issues.append(f"{reason}: {int(mask.sum())} rows")

    def values(column: str) -> npt.NDArray[np.float64]:
        return np.asarray(aligned.get_column(column).to_numpy(), dtype=np.float64)

    if mode == "bt_firth":
        if upstream_scores is None:
            checks["firth_candidates"] = {"status": "not_checked", "reason": "No upstream score-only table"}
            if strict:
                issues.append("Strict Firth comparison requires the paired upstream score-only table")
                gates["decisions"] = "failed"
        else:
            try:
                aligned = parity.compare_firth_candidates(aligned, upstream_scores)
            except AssertionError as error:
                checks["firth_candidates"] = {"status": "failed", "reason": str(error)}
                gates["decisions"] = "failed"
                issues.append(str(error))
            else:
                mismatches = aligned.get_column("candidate_mismatch").to_numpy()
                ambiguous = int(aligned.get_column("ambiguous_candidate").sum())
                checked = aligned.height - ambiguous
                if not checked:
                    gates["decisions"] = "failed"
                    issues.append("No unambiguous score-only Firth candidates to compare")
                unresolved = strict and ambiguous > 0
                checks["firth_candidates"] = {
                    "status": "failed" if mismatches.any() or not checked or unresolved else "consistent",
                    "p_threshold": parity.FIRTH_P_VALUE_THRESHOLD,
                    "checked": checked,
                    "ambiguous": ambiguous,
                    "mismatched": int(mismatches.sum()),
                }
                flag("decisions", "firth_candidate", mismatches)
                if unresolved:
                    gates["decisions"] = "failed"
                    issues.append(f"Unresolved Firth membership from rounded score: {ambiguous} rows")
                if strict:
                    aligned = aligned.with_columns(
                        pl.when(~pl.col("ambiguous_candidate"))
                        .then(pl.col("score_log10p") > -math.log10(parity.FIRTH_P_VALUE_THRESHOLD))
                        .alias("upstream_candidate")
                    )

    reference_failed = aligned.get_column("upstream_failed").to_numpy()
    observed_failed = (aligned.get_column("CORRECTION_STATUS") == "failed").fill_null(value=False).to_numpy()
    checks["failure_status"] = {
        "upstream": int(reference_failed.sum()),
        "native": int(observed_failed.sum()),
        "mismatched": int((reference_failed != observed_failed).sum()),
    }
    flag("decisions", "failure_status", reference_failed != observed_failed)
    reference_count, observed_count = values("N"), values("N_native")
    flag(
        "identity",
        "sample_count",
        (reference_count != observed_count)
        | ~np.isfinite(reference_count)
        | (reference_count <= 0)
        | (reference_count != np.floor(reference_count)),
    )
    summaries: dict[str, StatisticSummary] = {}
    for limit in workflow.tolerances:
        column, tolerance = limit.baseline_column, limit.absolute_tolerance
        actual, expected = values(f"{column}_native"), values(column)
        finite = np.isfinite(actual) & np.isfinite(expected)
        different = (actual != expected) & ~(np.isnan(actual) & np.isnan(expected))
        different[finite] = np.abs(actual[finite] - expected[finite]) >= tolerance
        if not finite.any():
            gates["validity"] = "failed"
            gates["agreement"] = "failed"
            issues.append(f"No finite pairs for {column}")
        for side, measurements, failed in (
            ("native", actual, observed_failed),
            ("upstream", expected, reference_failed),
        ):
            invalid = parity.invalid_statistic(column, measurements)
            # g masks all four failed statistics. v4.1 may retain BETA and SE.
            if column in {"CHISQ", "LOG10P"} or (column in {"BETA", "SE"} and side == "native"):
                invalid[failed] = ~np.isnan(measurements[failed])
            elif column in {"BETA", "SE"}:
                invalid &= ~(failed & np.isnan(measurements))
            flag("validity", f"invalid_{side}_{column}", invalid)
        flag("agreement", column, different)
        summaries[column] = measure_column(actual, expected, tolerance)
    checks["statistics"] = summaries
    if has_information:
        info = values("INFO")
        native_info = values("INFO_native")
        finite_info = np.isfinite(info) & np.isfinite(native_info)
        info_errors = np.abs(native_info[finite_info] - info[finite_info])
        checks["info"] = {
            "status": "diagnostic",
            "finite_pairs": int(info_errors.size),
            "nonfinite_masks": parity.nonfinite_counts(native_info, info),
            "above_1e-6": int(np.count_nonzero(info_errors > 1.0e-6)),
            "max_abs_error": float(info_errors.max()) if info_errors.size else None,
        }
    else:
        checks["info"] = {"status": "unavailable"}
    actual_beta, expected_beta = values("BETA_native"), values("BETA")
    sign_mask = np.isfinite(actual_beta) & np.isfinite(expected_beta) & (np.sign(actual_beta) != np.sign(expected_beta))
    checks["sign_mismatches"] = int(sign_mask.sum())
    flag("decisions", "effect_sign", sign_mask)
    classifications: dict[str, int] = {}
    decisions: dict[str, dict[str, int]] = {}
    decision_columns = [
        pl.col("BETA").sign().alias("upstream_sign"),
        pl.col("BETA_native").sign().alias("native_sign"),
    ]
    actual_significance, expected_significance = values("LOG10P_native"), values("LOG10P")
    for threshold in parity.SIGNIFICANCE_P_VALUE_THRESHOLDS:
        boundary = -math.log10(threshold)
        mask = (actual_significance > boundary) != (expected_significance > boundary)
        classifications[str(threshold)] = int(mask.sum())
        # Both thresholds are between 1 and 10 on the LOG10P scale. REGENIE v4.1
        # prints six significant digits, leaving up to half a unit in the last place.
        ambiguous_significance = np.abs(expected_significance - boundary) <= parity.SCORE_LOG10P_ROUNDING_RADIUS
        decisions[str(threshold)] = {
            "upstream": int(np.count_nonzero(expected_significance > boundary)),
            "native": int(np.count_nonzero(actual_significance > boundary)),
            "ambiguous_upstream": int(ambiguous_significance.sum()),
            "mismatched": int(mask.sum()),
        }
        for column, source in (("LOG10P", "upstream"), ("LOG10P_native", "native")):
            decision_columns.append(
                pl.when(pl.col(column).is_finite())
                .then(pl.col(column) > boundary)
                .alias(f"{source}_significant_{threshold}")
            )
        decision_columns.append(pl.lit(pl.Series(ambiguous_significance)).alias(f"ambiguous_upstream_{threshold}"))
        flag("decisions", f"significance_{threshold}", mask)
    checks["significance_mismatches"] = classifications
    checks["significance_decisions"] = decisions
    if strict:
        evidence_path = native_output_root / "parity-decisions.tsv"
        aligned.with_columns(decision_columns).sort(keys).write_csv(evidence_path, separator="\t")
        checks["decision_table"] = str(evidence_path)
    if discrepancy_flags:
        path = native_output_root / "parity-statistic-differences.tsv"
        # N, frequency and signal strength are retained for pre-specified discrepancy review.
        (
            aligned.with_columns(pl.Series(name, mask) for name, mask in discrepancy_flags.items())
            .filter(pl.any_horizontal(list(discrepancy_flags)))
            .with_columns(
                (2 * pl.col("N") * pl.min_horizontal("A1FREQ", 1 - pl.col("A1FREQ"))).alias("estimated_reference_MAC"),
            )
            .sort(keys)
            .write_csv(path, separator="\t")
        )
        checks["statistic_differences"] = str(path)
    checks["status"] = "failed" if issues else "passed"
    return checks


def compare_outputs(
    *,
    mode: str,
    upstream_table: Path,
    upstream_log: Path,
    native_output_root: Path,
    upstream_score_table: Path | None = None,
    strict: bool = False,
) -> dict[str, object]:
    """Compare a standard upstream table and log with one native phenotype directory.

    Args:
        mode: Paper matrix mode (qt, bt_score or bt_firth).
        upstream_table: Upstream additive association results.
        upstream_log: Log from the same upstream invocation.
        native_output_root: Directory containing exactly one native phenotype run.
        upstream_score_table: Matched upstream score-only table for the Firth candidate check.
        strict: Require complete Firth evidence and retain decisions for every key.

    Returns:
        JSON-serializable report with a passed or failed status. Discrepancy tables
        containing variant keys are written alongside the native output.

    Raises:
        ValueError: If an input cannot be read or interpreted.

    """
    if mode not in WORKFLOWS:
        raise ValueError(f"Unknown paper benchmark mode: {mode}")
    if upstream_score_table is not None and mode != "bt_firth":
        raise ValueError("A score-only candidate table is only valid for bt_firth")
    try:
        reference = parity.read_regenie_table(upstream_table)
        observed = parity.read_direct_parquet_dataset(native_output_root)
        report = compare_frames(
            reference,
            observed,
            mode=mode,
            upstream_log=upstream_log,
            native_output_root=native_output_root,
            upstream_scores=parity.read_regenie_table(upstream_score_table) if upstream_score_table else None,
            strict=strict,
        )
        if strict:
            sources = [upstream_table, upstream_log, *parity.direct_parquet_paths(native_output_root)]
            if upstream_score_table is not None:
                sources.append(upstream_score_table)
            report["output_sha256"] = {str(path): parity.sha256_file(path) for path in sources}
        return report
    except (pl.exceptions.PolarsError, AssertionError, OSError) as error:
        raise ValueError(f"Could not compare {mode} results: {error}") from error
