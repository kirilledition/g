"""Compare single-phenotype paper benchmark outputs with the upstream Step 2 oracle."""

from __future__ import annotations

import contextlib
import math
import sqlite3
import tempfile
import typing
from pathlib import Path

import numpy as np
import polars as pl

import tests.parity.harness as parity
import tooling.benchmark.paper_errors as errors
import tooling.benchmark.paper_sources as inputs

if typing.TYPE_CHECKING:
    import numpy.typing as npt

WORKFLOWS = {
    "qt": "quantitative_single_bgen_loco",
    "bt_score": "binary_score_only",
    "bt_firth": "binary_approximate_firth",
}

StatisticSummary = errors.StatisticSummary
INFO_CUTOFFS = (0.8, 0.9)


class Evidence:
    """Stage ordered diagnostic tables before replacing any published output."""

    def __init__(self, directory: Path, scratch: Path) -> None:
        """Use the output filesystem for final TSV files and scratch for intermediate blocks."""
        self.directory = directory
        self.scratch = scratch
        self.discrepancies = 0

    def record(
        self,
        frame: pl.DataFrame,
        decisions: list[pl.Expr],
        flags: dict[str, npt.NDArray[np.bool_]],
        *,
        strict: bool,
    ) -> None:
        """Preserve all strict decisions and store only discrepant rows for the final flag schema."""
        if strict:
            path = self.directory / "parity-decisions.tsv"
            with path.open("ab") as stream:
                frame.with_columns(decisions).sort(inputs.KEYS).write_csv(
                    stream,
                    separator="\t",
                    include_header=stream.tell() == 0,
                )
        if any(mask.any() for mask in flags.values()):
            differences = (
                frame.with_columns(pl.Series(name, mask) for name, mask in flags.items())
                .filter(pl.any_horizontal(list(flags)))
                .with_columns(
                    (2 * pl.col("N") * pl.min_horizontal("A1FREQ", 1 - pl.col("A1FREQ"))).alias(
                        "estimated_reference_MAC"
                    ),
                )
                .sort(inputs.KEYS)
            )
            differences.write_ipc(self.scratch / f"differences-{self.discrepancies}.arrow")
            self.discrepancies += 1

    def finish(self, counts: dict[str, int]) -> None:
        """Include every mismatch column observed anywhere, even on the first page."""
        if not self.discrepancies:
            return
        inactive = [f"mismatch_{name}" for name, count in counts.items() if not count]
        with (self.directory / "parity-statistic-differences.tsv").open("wb") as stream:
            for index in range(self.discrepancies):
                frame = pl.read_ipc(self.scratch / f"differences-{index}.arrow", memory_map=False)
                frame.drop(inactive).write_csv(stream, separator="\t", include_header=index == 0)

    def publish(self, destination: Path, report: dict[str, object]) -> None:
        """Install completed evidence tables next to the phenotype output."""
        for field, name in (
            ("key_differences", "parity-key-differences.tsv"),
            ("decision_table", "parity-decisions.tsv"),
            ("statistic_differences", "parity-statistic-differences.tsv"),
        ):
            staged = self.directory / name
            if staged.exists() and staged.stat().st_size:
                result = destination / name
                staged.replace(result)
                report[field] = str(result)
            else:
                # These three filenames are owned by the comparator. A later run
                # must not leave stale rows from a previous, different verdict.
                (destination / name).unlink(missing_ok=True)


class Findings:
    """Count per-row flags in protocol order across all aligned batches."""

    def __init__(self) -> None:
        """Track both failed checks and gates that are only meaningful globally."""
        self.gates = dict.fromkeys(("identity", "validity", "agreement", "decisions"), "not_evaluated")
        self.issues: list[str] = []
        self.counts: dict[str, int] = {}
        self.flags: dict[str, npt.NDArray[np.bool_]] = {}

    def flag(self, gate: str, reason: str, mask: npt.NDArray[np.bool_]) -> None:
        """Register a flag even for a clean batch, keeping column order stable."""
        count = int(mask.sum())
        self.counts[reason] = self.counts.get(reason, 0) + count
        self.flags[f"mismatch_{reason}"] = mask
        if count:
            self.gates[gate] = "failed"

    def summarize(self, statistics: dict[str, StatisticSummary], *, ambiguous: int, strict: bool) -> None:
        """Apply population-level requirements after all keys have been examined."""
        missing = {
            f"invalid_native_{column}": column for column, summary in statistics.items() if not summary["finite_pairs"]
        }
        for reason, count in self.counts.items():
            if reason in missing:
                self.gates["validity"] = "failed"
                self.gates["agreement"] = "failed"
                self.issues.append(f"No finite pairs for {missing[reason]}")
            if count:
                self.issues.append(f"{reason}: {count} rows")
            if reason == "firth_candidate" and strict and ambiguous:
                self.gates["decisions"] = "failed"
                self.issues.append(f"Unresolved Firth membership from rounded score: {ambiguous} rows")
        for column, summary in statistics.items():
            # A subtraction or an interpolated quantile can overflow even for two
            # finite inputs. Preserve counts and original TSVs in a failed report.
            if any(
                value is not None and not math.isfinite(value)
                for value in (summary["median_abs_error"], summary["p99_abs_error"], summary["max_abs_error"])
            ):
                self.gates["agreement"] = "failed"
                self.issues.append(f"Nonfinite absolute error summary for {column}")
                summary["median_abs_error"] = finite_or_none(summary["median_abs_error"])
                summary["p99_abs_error"] = finite_or_none(summary["p99_abs_error"])
                summary["max_abs_error"] = finite_or_none(summary["max_abs_error"])
        for name in self.gates:
            if self.gates[name] == "not_evaluated":
                self.gates[name] = "passed"


def finite_or_none(value: float | None) -> float | None:
    """Keep a numerical diagnostic representable in standard JSON."""
    return value if value is None or math.isfinite(value) else None


def values(frame: pl.DataFrame, column: str) -> npt.NDArray[np.float64]:
    """Use float64 for comparisons without changing the types retained in evidence."""
    return np.asarray(frame.get_column(column).to_numpy(), dtype=np.float64)


class Information:
    """Keep diagnostic INFO discrepancies separate from strict agreement."""

    def __init__(self) -> None:
        """Start with no INFO column observed."""
        self.finite = 0
        self.nonfinite: dict[str, dict[str, int]] = {}
        self.above = 0
        self.maximum: float | None = None
        self.selection = {
            str(cutoff): dict.fromkeys(("both", "upstream_only", "native_only", "neither", "upstream_at_cutoff"), 0)
            for cutoff in INFO_CUTOFFS
        }

    def add(self, frame: pl.DataFrame) -> list[pl.Expr]:
        """Count discrepancies and retain diagnostic selection flags without filtering any row."""
        if "INFO" not in frame.columns:
            return []
        info = values(frame, "INFO")
        native_info = values(frame, "INFO_native")
        finite = np.isfinite(info) & np.isfinite(native_info)
        differences = np.abs(native_info[finite] - info[finite])
        self.finite += int(differences.size)
        errors.add_nonfinite_counts(self.nonfinite, parity.nonfinite_counts(native_info, info))
        self.above += int(np.count_nonzero(differences > 1.0e-6))
        if differences.size:
            self.maximum = max(self.maximum or 0.0, float(differences.max()))

        columns: list[pl.Expr] = []
        for cutoff in INFO_CUTOFFS:
            upstream = np.isfinite(info) & (info >= cutoff)
            native = np.isfinite(native_info) & (native_info >= cutoff)
            totals = self.selection[str(cutoff)]
            totals["both"] += int(np.count_nonzero(upstream & native))
            totals["upstream_only"] += int(np.count_nonzero(upstream & ~native))
            totals["native_only"] += int(np.count_nonzero(~upstream & native))
            totals["neither"] += int(np.count_nonzero(~upstream & ~native))
            totals["upstream_at_cutoff"] += int(np.count_nonzero(info == cutoff))
            columns.append(pl.lit(pl.Series(upstream)).alias(f"upstream_info_ge_{cutoff}"))
            columns.append(pl.lit(pl.Series(native)).alias(f"native_info_ge_{cutoff}"))
        return columns

    def summary(self) -> dict[str, object]:
        """Return the diagnostic or label missing INFO explicitly."""
        if not self.nonfinite:
            return {"status": "unavailable"}
        return {
            "status": "diagnostic",
            "finite_pairs": self.finite,
            "nonfinite_masks": self.nonfinite,
            "above_1e-6": self.above,
            "selection": self.selection,
            "max_abs_error": finite_or_none(self.maximum),
        }


def check_statistics(
    aligned: pl.DataFrame,
    findings: Findings,
    workflow: parity.GoldenWorkflow,
    distributions: dict[str, errors.ErrorDistribution],
) -> None:
    """Check sample counts, failure locations, statistical validity and absolute tolerances."""
    reference_failed = aligned.get_column("upstream_failed").to_numpy()
    observed_failed = (aligned.get_column("CORRECTION_STATUS") == "failed").fill_null(value=False).to_numpy()
    findings.flag("decisions", "failure_status", reference_failed != observed_failed)
    reference_count, observed_count = values(aligned, "N"), values(aligned, "N_native")
    findings.flag(
        "identity",
        "sample_count",
        (reference_count != observed_count)
        | ~np.isfinite(reference_count)
        | (reference_count <= 0)
        | (reference_count != np.floor(reference_count)),
    )
    for limit in workflow.tolerances:
        column, tolerance = limit.baseline_column, limit.absolute_tolerance
        actual, expected = values(aligned, f"{column}_native"), values(aligned, column)
        finite = np.isfinite(actual) & np.isfinite(expected)
        different = (actual != expected) & ~(np.isnan(actual) & np.isnan(expected))
        different[finite] = np.abs(actual[finite] - expected[finite]) >= tolerance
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
            findings.flag("validity", f"invalid_{side}_{column}", invalid)
        findings.flag("agreement", column, different)
        distributions[column].add(actual, expected)


def check_decisions(
    aligned: pl.DataFrame,
    findings: Findings,
    decisions: dict[str, dict[str, int]],
) -> list[pl.Expr]:
    """Count discrepancies at both thresholds with the unaltered printing interval."""
    actual_beta, expected_beta = values(aligned, "BETA_native"), values(aligned, "BETA")
    sign_mask = np.isfinite(actual_beta) & np.isfinite(expected_beta) & (np.sign(actual_beta) != np.sign(expected_beta))
    findings.flag("decisions", "effect_sign", sign_mask)
    decision_columns = [
        pl.col("BETA").sign().alias("upstream_sign"),
        pl.col("BETA_native").sign().alias("native_sign"),
    ]
    actual_significance, expected_significance = values(aligned, "LOG10P_native"), values(aligned, "LOG10P")
    upstream_valid = ~aligned.get_column("upstream_failed").to_numpy() & np.isfinite(expected_significance)
    native_success = (aligned.get_column("CORRECTION_STATUS") == "success").fill_null(value=False).to_numpy()
    native_valid = native_success & np.isfinite(actual_significance)
    for threshold in parity.SIGNIFICANCE_P_VALUE_THRESHOLDS:
        boundary = -math.log10(threshold)
        # Compare in float64 once. Comparing the original Float32 column with a
        # scalar in Polars can round the boundary up to the stored value.
        upstream_significant = upstream_valid & (expected_significance > boundary)
        native_significant = native_valid & (actual_significance > boundary)
        mask = native_significant != upstream_significant
        # Both thresholds are between 1 and 10 on the LOG10P scale. REGENIE v4.1
        # prints six significant digits, leaving up to half a unit in the last place.
        ambiguous_significance = upstream_valid & (
            np.abs(expected_significance - boundary) <= parity.SCORE_LOG10P_ROUNDING_RADIUS
        )
        totals = decisions[str(threshold)]
        totals["upstream"] += int(np.count_nonzero(upstream_significant))
        totals["native"] += int(np.count_nonzero(native_significant))
        totals["ambiguous_upstream"] += int(ambiguous_significance.sum())
        totals["mismatched"] += int(mask.sum())
        for valid, source, significant in (
            (upstream_valid, "upstream", upstream_significant),
            (native_valid, "native", native_significant),
        ):
            decision_columns.append(
                pl.when(pl.lit(pl.Series(valid)))
                .then(pl.lit(pl.Series(significant)))
                .alias(f"{source}_significant_{threshold}")
            )
        decision_columns.append(pl.lit(pl.Series(ambiguous_significance)).alias(f"ambiguous_upstream_{threshold}"))
        findings.flag("decisions", f"significance_{threshold}", mask)
    return decision_columns


def compare_sources(
    sources: inputs.Sources,
    *,
    mode: str,
    upstream_log: Path,
    evidence: Evidence,
    strict: bool,
    firth_p_threshold: float,
) -> dict[str, object]:
    """Apply identical checks and generate equivalent evidence for either storage backend."""
    if mode == "bt_firth" and firth_p_threshold not in parity.SIGNIFICANCE_P_VALUE_THRESHOLDS:
        raise ValueError("Firth comparison requires one of the two release thresholds")
    workflow = parity.load_golden_metadata().workflow_by_identifier(WORKFLOWS[mode])
    findings = Findings()
    inventory = sources.inventory
    counts = sources.audit_keys(evidence.directory / "parity-key-differences.tsv")
    corrections = inventory.corrections(mode, upstream_log, findings.issues)
    if findings.issues:
        findings.gates["decisions"] = "failed"
    checks: dict[str, object] = {
        "strict": strict,
        "rows": counts,
        "corrections": corrections,
        "coverage": inventory.coverage(),
        "gates": findings.gates,
        "issues": findings.issues,
        "statistics": {},
    }
    findings.gates["identity"] = "passed"
    if not inventory.upstream or not inventory.native:
        findings.gates["identity"] = "failed"
        findings.issues.append("Empty association table")
    if inventory.invalid_test:
        findings.gates["identity"] = "failed"
        findings.issues.append("Upstream table contains tests other than ADD")
    if "reversed_allele_pairs" in counts:
        findings.gates["identity"] = "failed"
        findings.issues.append("Composite variant keys differ, including multiplicity or allele orientation")
    if "reversed_allele_pairs" in counts or not inventory.upstream:
        checks["status"] = "failed"
        return checks
    include_scores = False
    include_native_scores = False
    if mode == "bt_firth":
        reason = sources.score_error()
        if sources.scores is None:
            checks["firth_candidates"] = {"status": "not_checked", "reason": reason}
            if strict:
                findings.gates["decisions"] = "failed"
                findings.issues.append("Strict Firth comparison requires the paired upstream score-only table")
        elif reason:
            checks["firth_candidates"] = {"status": "failed", "reason": reason}
            findings.gates["decisions"] = "failed"
            findings.issues.append(reason)
        else:
            include_scores = True
        native_reason = sources.score_error(native=True)
        if sources.native_scores is None:
            checks["native_firth_candidates"] = {"status": "not_checked", "reason": native_reason}
        elif native_reason:
            checks["native_firth_candidates"] = {"status": "failed", "reason": native_reason}
            findings.gates["decisions"] = "failed"
            findings.issues.append(native_reason)
        else:
            include_native_scores = True

    information = Information()
    distributions = {
        limit.baseline_column: errors.ErrorDistribution(
            sources.connection, limit.baseline_column, limit.absolute_tolerance
        )
        for limit in workflow.tolerances
    }
    decisions = {
        str(threshold): dict.fromkeys(("upstream", "native", "ambiguous_upstream", "mismatched"), 0)
        for threshold in parity.SIGNIFICANCE_P_VALUE_THRESHOLDS
    }
    ambiguous = 0
    compared = 0
    for frame in sources.aligned(
        list(distributions),
        include_scores=include_scores,
        include_native_scores=include_native_scores,
        firth_p_threshold=firth_p_threshold,
    ):
        findings.flags.clear()
        compared += frame.height
        if include_scores:
            ambiguous += int(frame.get_column("ambiguous_candidate").sum())
            findings.flag("decisions", "firth_candidate", frame.get_column("candidate_mismatch").to_numpy())
            if strict:
                frame = frame.with_columns(
                    pl.when(~pl.col("ambiguous_candidate"))
                    .then(pl.col("score_log10p") > -math.log10(firth_p_threshold))
                    .alias("upstream_candidate")
                )
        if include_native_scores:
            findings.flag(
                "decisions", "native_firth_candidate", frame.get_column("native_candidate_mismatch").to_numpy()
            )
        check_statistics(frame, findings, workflow, distributions)
        columns = check_decisions(frame, findings, decisions)
        columns.extend(information.add(frame))
        evidence.record(frame, columns, findings.flags, strict=strict)
    if compared != inventory.native or compared != inventory.upstream:
        raise ValueError("Aligned blocks do not cover the complete input populations")
    if include_scores:
        mismatched = findings.counts["firth_candidate"]
        checked = compared - ambiguous
        if not checked:
            findings.gates["decisions"] = "failed"
            findings.issues.append("No unambiguous score-only Firth candidates to compare")
        checks["firth_candidates"] = {
            "status": "failed" if mismatched or not checked or (strict and ambiguous) else "consistent",
            "p_threshold": firth_p_threshold,
            "checked": checked,
            "ambiguous": ambiguous,
            "mismatched": mismatched,
        }
    if include_native_scores:
        mismatched = findings.counts["native_firth_candidate"]
        checks["native_firth_candidates"] = {
            "status": "failed" if mismatched else "consistent",
            "p_threshold": firth_p_threshold,
            "checked": compared,
            "mismatched": mismatched,
        }
    checks["failure_status"] = {
        "upstream": inventory.upstream_failed,
        "native": inventory.native_failed,
        "mismatched": findings.counts["failure_status"],
    }
    summaries = {name: distribution.summary() for name, distribution in distributions.items()}
    findings.summarize(summaries, ambiguous=ambiguous, strict=strict)
    checks["statistics"] = summaries
    checks["info"] = information.summary()
    checks["sign_mismatches"] = findings.counts["effect_sign"]
    checks["significance_mismatches"] = {name: entry["mismatched"] for name, entry in decisions.items()}
    checks["significance_decisions"] = decisions
    evidence.finish(findings.counts)
    checks["status"] = "failed" if findings.issues else "passed"
    return checks


def compare_frames(
    reference: pl.DataFrame,
    observed: pl.DataFrame,
    *,
    mode: str,
    upstream_log: Path,
    native_output_root: Path,
    upstream_scores: pl.DataFrame | None = None,
    native_scores: pl.DataFrame | None = None,
    firth_p_threshold: float = parity.FIRTH_P_VALUE_THRESHOLD,
    strict: bool = False,
) -> dict[str, object]:
    """Compare resident tables with the same whole-population gates as the disk route."""
    if native_scores is not None and mode != "bt_firth":
        raise ValueError("A score-only candidate table is only valid for bt_firth")
    sources = inputs.Sources.in_memory(reference, observed, upstream_scores, native_scores)
    with tempfile.TemporaryDirectory(dir=native_output_root, prefix=".parity-") as directory:
        evidence = Evidence(Path(directory), Path(directory))
        report = compare_sources(
            sources,
            mode=mode,
            upstream_log=upstream_log,
            evidence=evidence,
            strict=strict,
            firth_p_threshold=firth_p_threshold,
        )
        evidence.publish(native_output_root, report)
        return report


def compare_outputs(
    *,
    mode: str,
    upstream_table: Path,
    upstream_log: Path,
    native_output_root: Path,
    upstream_score_table: Path | None = None,
    native_score_root: Path | None = None,
    firth_p_threshold: float = parity.FIRTH_P_VALUE_THRESHOLD,
    strict: bool = False,
    parity_scratch: Path | None = None,
) -> dict[str, object]:
    """Compare a standard upstream table and log with one native phenotype directory.

    Args:
        mode: Paper matrix mode (qt, bt_score or bt_firth).
        upstream_table: Upstream additive association results.
        upstream_log: Log from the same upstream invocation.
        native_output_root: Directory containing exactly one native phenotype run.
        upstream_score_table: Matched upstream score-only table for the Firth candidate check.
        native_score_root: Paired score-only output of the same native implementation, when available.
        firth_p_threshold: Release threshold used for both Firth candidate checks.
        strict: Require complete upstream Firth evidence and retain decisions for every key.
        parity_scratch: Optional existing scratch directory for ordered, disk-backed comparison.

    Returns:
        JSON-serializable report with a passed or failed status. Discrepancy tables
        containing variant keys are written alongside the native output.

    Raises:
        ValueError: If an input cannot be read or interpreted.

    """
    if mode not in WORKFLOWS:
        raise ValueError(f"Unknown paper benchmark mode: {mode}")
    if (upstream_score_table is not None or native_score_root is not None) and mode != "bt_firth":
        raise ValueError("A score-only candidate table is only valid for bt_firth")
    if parity_scratch is not None and not parity_scratch.is_dir():
        raise ValueError(f"Parity scratch directory does not exist or is not a directory: {parity_scratch}")
    try:
        paths = parity.direct_parquet_paths(native_output_root)
        score_paths = parity.direct_parquet_paths(native_score_root) if native_score_root is not None else None
        with contextlib.ExitStack() as stack:
            staging = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=native_output_root, prefix=".parity-")))
            scratch = staging
            if parity_scratch is None:
                sources = inputs.Sources.in_memory(
                    parity.read_regenie_table(upstream_table),
                    pl.concat((pl.read_parquet(path) for path in paths), how="vertical"),
                    parity.read_regenie_table(upstream_score_table) if upstream_score_table else None,
                    pl.concat((pl.read_parquet(path) for path in score_paths), how="vertical") if score_paths else None,
                )
            else:
                scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=parity_scratch, prefix="g-parity-")))
                database = stack.enter_context(contextlib.closing(sqlite3.connect(scratch / "parity.sqlite3")))
                database.execute("PRAGMA temp_store=FILE")
                database.execute("PRAGMA mmap_size=0")
                database.execute("PRAGMA cache_size=-8192")
                sources = inputs.Sources.on_disk(database, upstream_table, paths, upstream_score_table, score_paths)
            evidence = Evidence(staging, scratch)
            report = compare_sources(
                sources,
                mode=mode,
                upstream_log=upstream_log,
                evidence=evidence,
                strict=strict,
                firth_p_threshold=firth_p_threshold,
            )
            if strict:
                outputs = [upstream_table, upstream_log, *paths]
                if upstream_score_table is not None:
                    outputs.append(upstream_score_table)
                if score_paths:
                    outputs.extend(score_paths)
                report["output_sha256"] = {str(path): parity.sha256_file(path) for path in outputs}
            evidence.publish(native_output_root, report)
            return report
    except (pl.exceptions.PolarsError, AssertionError, OSError, sqlite3.Error) as error:
        raise ValueError(f"Could not compare {mode} results: {error}") from error
