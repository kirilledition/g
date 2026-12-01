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
# Upstream prints frequencies as text, while g stores float32.
FREQUENCY_TOLERANCE = 1e-6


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
        "nonfinite_masks": {
            name: {
                "upstream": int(predicate(reference).sum()),
                "native": int(predicate(observed).sum()),
                "mismatched": int(np.count_nonzero(predicate(reference) != predicate(observed))),
            }
            for name, predicate in (("nan", np.isnan), ("posinf", np.isposinf), ("neginf", np.isneginf))
        },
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
    # Only binary outputs have a score/Firth method contract.
    if mode != "qt" and (invalid.fill_null(value=True) | ((~firth) & (status == "failed"))).any():
        issues.append("Invalid binary correction method/status")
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
    checks: dict[str, object] = {
        "rows": counts,
        "issues": issues,
        "statistics": {},
        "corrections": compare_corrections(mode, observed, upstream_log, issues),
    }
    if reference.height == 0 or observed.height == 0:
        issues.append("Empty association table")
    if reference.get_column("TEST").null_count() or (reference.get_column("TEST") != "ADD").any():
        issues.append("Upstream table contains tests other than ADD")
    if differences.height:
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
    columns = ["N", "A1FREQ", *statistics]
    aligned = reference.select(*keys, *columns).join(
        observed.select(*keys, *columns),
        on=keys,
        how="inner",
        suffix="_native",
        validate="1:1",
    )
    discrepancy_flags: dict[str, npt.NDArray[np.bool_]] = {}

    def flag(reason: str, mask: npt.NDArray[np.bool_]) -> None:
        if mask.any():
            discrepancy_flags[f"mismatch_{reason}"] = mask
            issues.append(f"{reason}: {int(mask.sum())} rows")

    def values(column: str) -> npt.NDArray[np.float64]:
        return np.asarray(aligned.get_column(column).to_numpy(), dtype=np.float64)

    reference_count, observed_count = values("N"), values("N_native")
    flag(
        "sample_count",
        (reference_count != observed_count) | ~np.isfinite(reference_count) | (reference_count <= 0),
    )
    summaries: dict[str, StatisticSummary] = {}
    thresholds = {
        "A1FREQ": FREQUENCY_TOLERANCE,
        **{t.baseline_column: t.absolute_tolerance for t in workflow.tolerances},
    }
    for column, tolerance in thresholds.items():
        actual, expected = values(f"{column}_native"), values(column)
        finite = np.isfinite(actual) & np.isfinite(expected)
        different = (actual != expected) & ~(np.isnan(actual) & np.isnan(expected))
        different[finite] = np.abs(actual[finite] - expected[finite]) >= tolerance
        if column == "A1FREQ":
            different |= ~finite | (actual < 0) | (expected < 0) | (actual > 1) | (expected > 1)
        flag(column, different)
        summaries[column] = measure_column(actual, expected, tolerance)
    checks["statistics"] = summaries
    actual_beta, expected_beta = values("BETA_native"), values("BETA")
    sign_mask = np.isfinite(actual_beta) & np.isfinite(expected_beta) & (np.sign(actual_beta) != np.sign(expected_beta))
    checks["sign_mismatches"] = int(sign_mask.sum())
    flag("effect_sign", sign_mask)
    classifications: dict[str, int] = {}
    actual_significance, expected_significance = values("LOG10P_native"), values("LOG10P")
    for threshold in parity.SIGNIFICANCE_P_VALUE_THRESHOLDS:
        boundary = -math.log10(threshold)
        mask = (actual_significance > boundary) != (expected_significance > boundary)
        classifications[str(threshold)] = int(mask.sum())
        flag(f"significance_{threshold}", mask)
    checks["significance_mismatches"] = classifications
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
    *, mode: str, upstream_table: Path, upstream_log: Path, native_output_root: Path
) -> dict[str, object]:
    """Compare a standard upstream table and log with one native phenotype directory.

    Args:
        mode: Paper matrix mode (qt, bt_score or bt_firth).
        upstream_table: Upstream additive association results.
        upstream_log: Log from the same upstream invocation.
        native_output_root: Directory containing exactly one native phenotype run.

    Returns:
        JSON-serializable report with a passed or failed status. Discrepancy tables
        containing variant keys are written alongside the native output.

    Raises:
        ValueError: If an input cannot be read or interpreted.

    """
    if mode not in WORKFLOWS:
        raise ValueError(f"Unknown paper benchmark mode: {mode}")
    try:
        reference = parity.read_regenie_table(upstream_table)
        observed = parity.read_direct_parquet_dataset(native_output_root)
        return compare_frames(
            reference, observed, mode=mode, upstream_log=upstream_log, native_output_root=native_output_root
        )
    except (pl.exceptions.PolarsError, AssertionError, OSError) as error:
        raise ValueError(f"Could not compare {mode} results: {error}") from error
