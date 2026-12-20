"""Reject equal-size sample substitutions and invalid one-marker QT comparisons."""

from __future__ import annotations

import math
import typing

import polars as pl
import pytest

from tooling.benchmark import mask_replay

if typing.TYPE_CHECKING:
    from pathlib import Path

STATISTICS = {"A1FREQ": 0.25, "INFO": 1.0, "BETA": 0.3, "SE": 0.14, "CHISQ": 4.5, "LOG10P": 1.5}


@pytest.fixture
def masks(tmp_path: Path) -> dict[mask_replay.Sample, mask_replay.Mask]:
    return mask_replay.prepare_inputs(tmp_path)


def test_roster_checks_membership_and_order(tmp_path: Path, masks: dict[mask_replay.Sample, mask_replay.Mask]) -> None:
    first = masks[mask_replay.Sample.Y1]
    second = masks[mask_replay.Sample.Y2]
    overlap = masks[mask_replay.Sample.INTERSECTION]
    assert len(first.identifiers) == len(second.identifiers) == 144
    assert len(set(first.identifiers).union(second.identifiers)) == 240
    assert len(overlap.identifiers) == 48
    assert overlap.identifiers == [pair for pair in first.identifiers if pair in second.identifiers]
    assert (tmp_path / "intersection.keep").read_text().splitlines() == overlap.identifiers

    path = tmp_path / "result.regenie.ids"
    path.write_text("\n".join(first.identifiers).replace(" ", "\t"))
    mask_replay.validate_roster(path, first)
    for invalid in (
        second.identifiers,
        first.identifiers[::-1],
        [first.identifiers[1], *first.identifiers[1:]],
        ["other " + first.identifiers[0].split()[1], *first.identifiers[1:]],
        first.identifiers[:-1],
    ):
        path.write_text("\n".join(invalid))
        with pytest.raises(ValueError):
            mask_replay.validate_roster(path, first)


def test_native_fingerprint_requires_identity_and_count(masks: dict[mask_replay.Sample, mask_replay.Mask]) -> None:
    first = masks[mask_replay.Sample.Y1]
    second = masks[mask_replay.Sample.Y2]
    assert first.fingerprint != second.fingerprint
    plan: mask_replay.Record = {"sample_set_fingerprint": first.fingerprint, "sample_count": 144}
    mask_replay.validate_fingerprint(plan, first)
    with pytest.raises(ValueError):
        mask_replay.validate_fingerprint(plan, second)
    for field in plan:
        with pytest.raises(ValueError):
            mask_replay.validate_fingerprint({key: value for key, value in plan.items() if key != field}, first)
    with pytest.raises(ValueError):
        mask_replay.validate_fingerprint({**plan, "sample_count": 48}, first)


@pytest.mark.parametrize("native", [False, True])
def test_require_one_valid_oriented_result(masks: dict[mask_replay.Sample, mask_replay.Mask], *, native: bool) -> None:
    status = (
        {"CORRECTION_METHOD": "score", "CORRECTION_STATUS": "success"} if native else {"TEST": "ADD", "EXTRA": "NA"}
    )
    key = {"CHROM": "22", "GENPOS": 100001, "ID": "toy01", "ALLELE0": "A", "ALLELE1": "G"}
    frame = pl.DataFrame([{**key, **status, "N": 144, **STATISTICS}])
    mask = masks[mask_replay.Sample.Y1]
    assert mask_replay.validate_result(frame, mask, native=native) == STATISTICS
    for invalid in (frame.clear(), pl.concat([frame, frame]), frame.drop("BETA")):
        with pytest.raises(ValueError):
            mask_replay.validate_result(invalid, mask, native=native)
    for field in STATISTICS:
        for value in (None, math.nan, math.inf):
            with pytest.raises(ValueError):
                mask_replay.validate_result(frame.with_columns(pl.lit(value).alias(field)), mask, native=native)
    bad_status = (
        {"CORRECTION_METHOD": "firth", "CORRECTION_STATUS": "failed"}
        if native
        else {
            "TEST": "DOM",
            "EXTRA": "TEST_FAIL",
        }
    )
    wrong_key = {"CHROM": "21", "GENPOS": 100002, "ID": "toy02", "ALLELE0": "T", "ALLELE1": "C"}
    invalid_values = {"N": 48, "A1FREQ": 0.75, "SE": 0.0, "CHISQ": -1.0, "LOG10P": -1.0}
    for field, replacement in {**wrong_key, **bad_status, **invalid_values}.items():
        with pytest.raises(ValueError):
            mask_replay.validate_result(frame.with_columns(pl.lit(replacement).alias(field)), mask, native=native)


@pytest.mark.parametrize(
    ("field", "limit"),
    [("A1FREQ", 1e-6), ("BETA", 0.001), ("SE", 0.001), ("CHISQ", 0.015), ("LOG10P", 0.015)],
)
def test_absolute_limits_are_exclusive(field: str, limit: float) -> None:
    reference = {**STATISTICS, field: limit}
    edge = {**STATISTICS, field: 2 * limit}
    inside = {**STATISTICS, field: math.nextafter(2 * limit, 0.0)}
    assert mask_replay.compare_results(reference, inside)["passed"]
    comparison = mask_replay.compare_results(reference, edge)
    assert comparison[f"abs_{field}"] == limit
    assert not comparison["within_limits"]
    assert not comparison["passed"]


@pytest.mark.parametrize(("threshold", "decision"), [(0.05, "same_nominal"), (5e-8, "same_genome")])
def test_strict_decisions_survive_close_numeric_agreement(threshold: float, decision: str) -> None:
    cutoff = -math.log10(threshold)
    reference = {**STATISTICS, "LOG10P": cutoff}
    observed = {**STATISTICS, "LOG10P": math.nextafter(cutoff, math.inf)}
    comparison = mask_replay.compare_results(reference, observed)
    assert comparison["within_limits"]
    assert not comparison[decision]
    assert not comparison["passed"]


@pytest.mark.parametrize("effect", [0.0, -0.00001])
def test_sign_including_zero_overrides_close_effects(effect: float) -> None:
    comparison = mask_replay.compare_results({**STATISTICS, "BETA": 0.00001}, {**STATISTICS, "BETA": effect})
    assert comparison["within_limits"]
    assert not comparison["same_sign"]
    assert not comparison["passed"]


def test_expected_official_contrast_cannot_hide_a_failed_control(
    tmp_path: Path, masks: dict[mask_replay.Sample, mask_replay.Mask]
) -> None:
    first = mask_replay.Sample.Y1
    second = mask_replay.Sample.Y2
    outcomes = {
        first: STATISTICS.copy(),
        second: dict(STATISTICS, BETA=-0.13, SE=0.13, CHISQ=0.9, LOG10P=0.46),
    }
    results: mask_replay.Measurements = dict.fromkeys(mask_replay.Analysis, outcomes)
    results[mask_replay.Analysis.BATCH] = {
        first: dict(STATISTICS, BETA=0.2, SE=0.11, CHISQ=3.2, LOG10P=1.1),
        second: dict(STATISTICS, BETA=-0.09, SE=0.11, CHISQ=0.65, LOG10P=0.38),
    }
    mask_replay.report(tmp_path, results, masks)
    checks = pl.read_csv(tmp_path / "checks.tsv", separator="\t")
    assert checks.height == 10
    assert checks["expected_result"].all()
    assert checks.filter(~pl.col("passed"))["analysis"].to_list() == ["batch", "batch"]

    for analysis in (mask_replay.Analysis.NATIVE_BATCH, mask_replay.Analysis.STRICT, mask_replay.Analysis.BATCH):
        directory = tmp_path / analysis
        directory.mkdir()
        replacement = dict(outcomes[first], BETA=-0.3)
        with pytest.raises(ValueError):
            mask_replay.report(directory, {**results, analysis: {**results[analysis], first: replacement}}, masks)

    # Keep the strict and restricted results identical so only the rounding window can trigger the failure.
    for threshold in (0.05, 5e-8):
        directory = tmp_path / str(threshold)
        directory.mkdir()
        ambiguous = dict(STATISTICS, LOG10P=-math.log10(threshold) + 0.000004)
        for analysis in (mask_replay.Analysis.STRICT, mask_replay.Analysis.KEEP):
            results[analysis] = {**outcomes, first: ambiguous}
        with pytest.raises(ValueError):
            mask_replay.report(directory, results, masks)
