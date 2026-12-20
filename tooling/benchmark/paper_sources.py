"""Inspect complete comparison inputs before evaluating statistical blocks."""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass

import polars as pl

import tests.parity.harness as parity
import tooling.benchmark.paper_storage as storage

if typing.TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterator
    from pathlib import Path


KEYS = list(parity.VARIANT_KEY_COLUMNS)


@dataclass
class Inventory:
    """Track table-wide checks before joining, including rows without matching keys."""

    upstream: int = 0
    upstream_failed: int = 0
    invalid_test: bool = False
    native: int = 0
    native_success: int = 0
    native_failed: int = 0
    invalid_status: bool = False
    corrected: int = 0
    correction_failures: int = 0

    def count_upstream(self, frame: pl.DataFrame) -> None:
        """Record test types and reference failure markers."""
        tests = frame.get_column("TEST")
        self.upstream += frame.height
        self.upstream_failed += int(parity.upstream_failure_mask(frame).sum())
        self.invalid_test |= bool(tests.null_count() or (tests != "ADD").any())

    def count_native(self, frame: pl.DataFrame) -> None:
        """Count corrections separately from the reported status of every test."""
        method = frame.get_column("CORRECTION_METHOD")
        status = frame.get_column("CORRECTION_STATUS")
        firth = method == "firth_approximate"
        invalid = (~method.is_in(["score", "firth_approximate"])) | (~status.is_in(["failed", "success"]))
        self.invalid_status |= bool((invalid.fill_null(value=True) | ((~firth) & (status == "failed"))).any())
        self.native += frame.height
        self.native_success += int((status == "success").sum())
        self.native_failed += int((status == "failed").sum())
        self.corrected += int(firth.sum())
        self.correction_failures += int((firth & (status == "failed")).sum())

    def corrections(self, mode: str, log_path: Path, issues: list[str]) -> dict[str, object]:
        """Compare the full native counts against the upstream Firth log once."""
        reference = parity.parse_regenie_correction_summary(log_path)
        if (mode == "bt_firth") != (reference is not None):
            issues.append("Upstream Firth log summary inconsistent with the requested mode")
        if self.invalid_status:
            issues.append("Invalid correction method/status")
        native = parity.RegenieCorrectionSummary(self.corrected, self.correction_failures)
        if native != (reference or parity.RegenieCorrectionSummary(0, 0)):
            issues.append("Firth correction/failure totals differ")
        return {"upstream": dataclasses.asdict(reference) if reference else None, "native": dataclasses.asdict(native)}

    def coverage(self) -> dict[str, dict[str, int]]:
        """Report every input row, even on a failed identity check."""
        return {
            "upstream": {
                "tested": self.upstream,
                "success": self.upstream - self.upstream_failed,
                "failed": self.upstream_failed,
                "excluded_from_comparison": 0,
            },
            "native": {
                "tested": self.native,
                "success": self.native_success,
                "failed": self.native_failed,
                "excluded_from_comparison": 0,
            },
        }


def key_audit(reference: pl.DataFrame, observed: pl.DataFrame) -> pl.DataFrame:
    """Find missing or duplicated full variant keys before joining statistics."""
    return (
        reference.group_by(KEYS)
        .len(name="upstream_count")
        .join(observed.group_by(KEYS).len(name="native_count"), on=KEYS, how="full", coalesce=True)
        .with_columns(pl.col("upstream_count", "native_count").fill_null(0))
        .filter((pl.col("upstream_count") != 1) | (pl.col("native_count") != 1))
        .sort(*KEYS, "upstream_count")
    )


type Table = pl.DataFrame | storage.DiskTable


def blocks(table: Table) -> Iterator[pl.DataFrame]:
    """Read one in-memory frame or ordered disk batches."""
    if isinstance(table, pl.DataFrame):
        yield table
    else:
        yield from table.batches()


@dataclass(frozen=True)
class Sources:
    """Complete input populations and their optional disk-backed ordering."""

    reference: Table
    observed: Table
    scores: Table | None
    native_scores: Table | None
    inventory: Inventory
    connection: sqlite3.Connection | None

    @classmethod
    def in_memory(
        cls,
        reference: pl.DataFrame,
        observed: pl.DataFrame,
        scores: pl.DataFrame | None,
        native_scores: pl.DataFrame | None,
    ) -> Sources:
        """Inspect the resident input tables without a trip through SQLite."""
        inventory = Inventory()
        inventory.count_upstream(reference)
        inventory.count_native(observed)
        return cls(
            parity.cast_variant_key_columns(reference),
            parity.cast_variant_key_columns(observed),
            scores,
            native_scores,
            inventory,
            None,
        )

    @classmethod
    def on_disk(
        cls,
        connection: sqlite3.Connection,
        upstream: Path,
        native: tuple[Path, ...],
        scores: Path | None,
        native_scores: tuple[Path, ...] | None,
    ) -> Sources:
        """Index every source by full key, retaining duplicates and native dtypes."""
        inventory = Inventory()
        reference = storage.DiskTable(connection, storage.TableName.UPSTREAM)
        observed = storage.DiskTable(connection, storage.TableName.NATIVE)
        for frame in storage.reference_batches(upstream):
            inventory.count_upstream(frame)
            reference.append(parity.cast_variant_key_columns(frame))
        for frame in storage.native_batches(native):
            inventory.count_native(frame)
            statistics = ["N", "A1FREQ", "BETA", "SE", "CHISQ", "LOG10P"]
            if "INFO" in frame.columns:
                statistics.append("INFO")
            selected = frame.select(*KEYS, *statistics, "CORRECTION_METHOD", "CORRECTION_STATUS")
            observed.append(parity.cast_variant_key_columns(selected))
        candidates = None
        if scores is not None:
            candidates = storage.DiskTable(connection, storage.TableName.SCORES)
            for frame in storage.reference_batches(scores):
                candidates.append(parity.cast_variant_key_columns(frame))
        native_candidates = None
        if native_scores is not None:
            native_candidates = storage.DiskTable(connection, storage.TableName.NATIVE_SCORES)
            for frame in storage.native_batches(native_scores):
                selected = frame.select(*KEYS, "N", "CHISQ", "LOG10P", "CORRECTION_METHOD", "CORRECTION_STATUS")
                native_candidates.append(parity.cast_variant_key_columns(selected))
        return cls(reference, observed, candidates, native_candidates, inventory, connection)

    def audit_keys(self, path: Path) -> dict[str, int]:
        """Emit globally sorted, full-key multiplicities for unequal or duplicate keys."""
        counts = {
            "upstream": self.inventory.upstream,
            "native": self.inventory.native,
            "upstream_only": 0,
            "native_only": 0,
            "upstream_duplicate_keys": 0,
            "native_duplicate_keys": 0,
        }
        memory = None
        if isinstance(self.reference, pl.DataFrame) and isinstance(self.observed, pl.DataFrame):
            memory = key_audit(self.reference, self.observed)
            differences = iter([memory])
        elif self.connection is not None:
            differences = storage.key_differences(self.connection)
        else:
            raise ValueError("Inconsistent parity input storage")
        with path.open("wb") as stream:
            for frame in differences:
                if not frame.height:
                    continue
                frame.write_csv(stream, separator="\t", include_header=stream.tell() == 0)
                upstream = frame.get_column("upstream_count")
                native = frame.get_column("native_count")
                counts["upstream_only"] += int((native == 0).sum())
                counts["native_only"] += int((upstream == 0).sum())
                counts["upstream_duplicate_keys"] += int((upstream > 1).sum())
                counts["native_duplicate_keys"] += int((native > 1).sum())
            if not stream.tell():
                return counts
        if memory is not None:
            upstream_only = memory.filter(pl.col("native_count") == 0).select(*KEYS)
            native_only = memory.filter(pl.col("upstream_count") == 0).select(*KEYS)
            reversed_keys = native_only.rename({"ALLELE0": "ALLELE1", "ALLELE1": "ALLELE0"})
            counts["reversed_allele_pairs"] = upstream_only.join(reversed_keys, on=KEYS, how="semi").height
        elif self.connection is not None:
            counts["reversed_allele_pairs"] = storage.reversed_allele_pairs(self.connection)
        return counts

    def score_error(self, *, native: bool = False) -> str | None:
        """Preflight the entire score population before retaining any candidate flags.

        The harness checks an in-memory score table in a single call. For disk
        inputs the checks must keep the same precedence even when the offending
        row is in a later block, or the score table has a different length.
        """
        scores = self.native_scores if native else self.scores
        results = self.observed if native else self.reference
        if scores is None:
            return "No native score-only table" if native else "No upstream score-only table"
        if isinstance(results, pl.DataFrame) and isinstance(scores, pl.DataFrame):
            try:
                parity.align_firth_scores(results.select(*KEYS, "N"), scores, native=native)
            except AssertionError as error:
                return str(error)
            return None
        if self.connection is None:
            raise ValueError("Missing score database")
        count = 0
        null_keys = invalid_test = failed = different_keys = different_counts = invalid_score = False
        invalid_precision = False
        references = blocks(results)
        for frame in blocks(scores):
            count += frame.height
            null_keys |= any(frame.get_column(key).null_count() for key in KEYS)
            if native:
                invalid_precision |= any(frame.schema[column] != pl.Float64 for column in ("CHISQ", "LOG10P"))
                invalid_test |= parity.invalid_native_scores(frame)
            else:
                tests = frame.get_column("TEST")
                invalid_test |= bool(tests.null_count() or (tests != "ADD").any())
                failed |= bool(parity.upstream_failure_mask(frame).any())
            score = frame.get_column("LOG10P")
            invalid_score |= bool((~score.is_finite() | (score < 0)).fill_null(value=True).any())
            reference = next(references, None)
            if reference is None or not reference.select(KEYS).equals(frame.select(KEYS)):
                different_keys = True
            else:
                different_counts |= bool(
                    (reference.get_column("N") != frame.get_column("N")).fill_null(value=True).any()
                )
        source = "Native" if native else "REGENIE"
        label = "Native score-only" if native else "Score-only"
        if null_keys:
            return f"{source} score-only results contain null variant keys"
        table = storage.TableName.NATIVE_SCORES if native else storage.TableName.SCORES
        duplicates = storage.scores_duplicate_keys(self.connection, table)
        if duplicates:
            return f"{source} score-only results contain {duplicates} duplicate composite variant keys"
        if count != (self.inventory.native if native else self.inventory.upstream) or not count:
            return f"{label} and Firth row counts differ or are empty"
        if invalid_precision:
            return "Native score-only CHISQ and LOG10P must be Float64"
        if invalid_test:
            if native:
                return "Native score-only evidence requires successful score tests"
            return "Score-only evidence must contain only ADD tests"
        if failed:
            return "Score-only evidence contains failed tests"
        if different_keys:
            return f"{label} and Firth variant keys differ"
        if different_counts:
            return f"{label} and Firth sample counts differ"
        if invalid_score:
            return f"{label} LOG10P must be finite and nonnegative"
        return None

    def aligned(
        self,
        statistics: list[str],
        *,
        include_scores: bool,
        include_native_scores: bool,
        firth_p_threshold: float,
    ) -> Iterator[pl.DataFrame]:
        """Produce matched blocks only after global identity and score checks."""
        candidates = blocks(self.scores) if include_scores and self.scores is not None else None
        native_candidates = (
            blocks(self.native_scores) if include_native_scores and self.native_scores is not None else None
        )
        for reference, observed in zip(blocks(self.reference), blocks(self.observed), strict=True):
            columns = ["N", *statistics]
            if "INFO" in reference.columns and "INFO" in observed.columns:
                columns.append("INFO")
            extra = pl.col("EXTRA") if "EXTRA" in reference.columns else pl.lit(None, dtype=pl.String).alias("EXTRA")
            aligned = reference.select(*KEYS, *columns, parity.upstream_failure_mask(reference), extra).join(
                observed.select(*KEYS, *columns, "CORRECTION_METHOD", "CORRECTION_STATUS"),
                on=KEYS,
                how="inner",
                suffix="_native",
                validate="1:1",
            )
            if aligned.height != reference.height or aligned.height != observed.height:
                raise ValueError("Incomplete parity block after key validation")
            if candidates is not None:
                aligned = parity.compare_firth_candidates(aligned, next(candidates), p_threshold=firth_p_threshold)
            if native_candidates is not None:
                aligned = parity.compare_native_firth_candidates(
                    aligned, next(native_candidates), p_threshold=firth_p_threshold
                )
            yield aligned
