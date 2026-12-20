"""Validate LDL-C table preparation with invented participants."""

from __future__ import annotations

import sys
import typing

import polars as pl
import pytest

from deploy.workbench import prepare_ldlc_pilot

if typing.TYPE_CHECKING:
    from pathlib import Path


def write_inputs(directory: Path, *, variation: pl.Expr, shuffle: bool) -> None:
    """Write independent clinical and genomic input tables in reproducibly permuted order."""
    rows = pl.DataFrame({"index": list(range(55))}).with_columns(
        pl.col("index").cast(pl.String).str.pad_start(4, "0").alias("person_id"),
        (18.5 + pl.col("index") % 45).alias("age_at_ldl"),
        (pl.col("index") % 2).alias("sex_binary"),
    )
    clinical = rows.filter(pl.col("index") != 1).with_columns(variation.alias("ldl_adjusted_mg_dl"))
    genetic = rows.filter(pl.col("index") != 2).with_columns(
        pl.lit("0").alias("FID"),
        pl.col("person_id").alias("IID"),
        *[(pl.col("index") / divisor).alias(f"PC{divisor}") for divisor in range(1, 6)],
    )
    if shuffle:
        clinical = clinical.sample(fraction=1, shuffle=True, seed=17)
        genetic = genetic.sample(fraction=1, shuffle=True, seed=41)
    clinical.select("person_id", "ldl_adjusted_mg_dl", "age_at_ldl", "sex_binary").write_csv(directory / "ldlc.csv")
    genetic.select("person_id", "FID", "IID", *prepare_ldlc_pilot.PRINCIPAL_COMPONENTS).write_csv(
        directory / "eligible.tsv", separator="\t"
    )


EXPLAINED_LDLC = 62 + 1.25 * pl.col("age_at_ldl") + 3.5 * pl.col("sex_binary")


@pytest.mark.parametrize("values", [pl.lit(114.5), EXPLAINED_LDLC], ids=["constant", "age-and-sex"])
def test_reject_uninformative_residuals(tmp_path: Path, values: pl.Expr) -> None:
    """An exact fit may produce distinct roundoff-sized residuals which must never be ranked."""
    write_inputs(tmp_path, variation=values, shuffle=False)
    destination = tmp_path / "result"
    with pytest.raises(ValueError, match="no residual variation"):
        prepare_ldlc_pilot.prepare_tables(tmp_path / "ldlc.csv", tmp_path / "eligible.tsv", destination, 36)
    assert not destination.exists()


def test_stable_analysis_under_input_reordering(tmp_path: Path) -> None:
    """Cohort, transformed phenotype and covariates survive independent source-row permutations."""
    values = EXPLAINED_LDLC + (pl.col("index") ** 2 % 19)
    for shuffle, name in ((False, "original"), (True, "permuted")):
        write_inputs(tmp_path, variation=values, shuffle=shuffle)
        prepare_ldlc_pilot.prepare_tables(tmp_path / "ldlc.csv", tmp_path / "eligible.tsv", tmp_path / name, 36)
    for name in ("keep.tsv", "phenotypes.tsv", "covariates.tsv"):
        original = (tmp_path / "original" / name).read_bytes()
        assert len(original.splitlines()) == 37
        assert original == (tmp_path / "permuted" / name).read_bytes()


@pytest.mark.parametrize("sample_count", [36, 51])
def test_exclude_before_sampling_and_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_count: int
) -> None:
    """Match an independently prefiltered cohort, including after permuting all three inputs."""
    values = EXPLAINED_LDLC + (pl.col("index") ** 2 % 19)
    measurements = tmp_path / "ldlc.csv"
    genetics = tmp_path / "eligible.tsv"
    exclusions = tmp_path / "exclusions.tsv"
    expected = tmp_path / "prefiltered"
    write_inputs(tmp_path, variation=values, shuffle=False)
    # The fixture maps person_id to IID. Remove just two complete participants.
    clinical = pl.read_csv(measurements, schema_overrides={"person_id": pl.String})
    clinical.filter(~pl.col("person_id").is_in(["0003", "0006"])).write_csv(measurements)
    prepare_ldlc_pilot.prepare_tables(measurements, genetics, expected, sample_count)

    # Shared family, shared IID, leading zeros and unrelated release entries must not cause extra exclusions.
    pairs = ["0\t0003", "0\t0006", "00\t0004", "0\t5", "9\t9999"]
    for shuffle, name in ((False, "original"), (True, "permuted")):
        write_inputs(tmp_path, variation=values, shuffle=shuffle)
        records = pairs[::-1] if shuffle else pairs
        exclusions.write_text(("#FID" if shuffle else "FID") + "\tIID\n" + "\n".join(records) + "\n")
        destination = tmp_path / name
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prepare_ldlc_pilot",
                "--measurements",
                str(measurements),
                "--eligible-samples",
                str(genetics),
                "--exclusions",
                str(exclusions),
                "--out",
                str(destination),
                "--sample-count",
                str(sample_count),
            ],
        )
        prepare_ldlc_pilot.main()
        for table in ("keep.tsv", "phenotypes.tsv", "covariates.tsv"):
            assert (destination / table).read_bytes() == (expected / table).read_bytes()


@pytest.mark.parametrize("entries", ["", "1\t0004\n0\t4\n"])
def test_nonmatching_exclusions_preserve_legacy_output(tmp_path: Path, entries: str) -> None:
    """Header-only and out-of-cohort exclusions have no effect on the seeded selection."""
    write_inputs(tmp_path, variation=EXPLAINED_LDLC + (pl.col("index") ** 2 % 19), shuffle=False)
    exclusions = tmp_path / "exclusions.tsv"
    exclusions.write_text("FID\tIID\n" + entries)
    for name, path in (("legacy", None), ("filtered", exclusions)):
        prepare_ldlc_pilot.prepare_tables(
            tmp_path / "ldlc.csv", tmp_path / "eligible.tsv", tmp_path / name, 36, exclusions=path
        )
    for table in ("keep.tsv", "phenotypes.tsv", "covariates.tsv"):
        assert (tmp_path / "filtered" / table).read_bytes() == (tmp_path / "legacy" / table).read_bytes()


@pytest.mark.parametrize(
    ("entries", "error"),
    [
        ("0\t0003\n0\t0006\n", "Only 51 complete participants available for requested 52"),
        ("0\t0003\n0\t0003\n", "duplicate FID/IID pairs"),
        ("0\t\n", "IID must be nonempty"),
    ],
)
def test_invalid_exclusions_or_insufficient_cohort(tmp_path: Path, entries: str, error: str) -> None:
    """Reject invalid identities and shortfalls before writing any analysis tables."""
    write_inputs(tmp_path, variation=EXPLAINED_LDLC + (pl.col("index") ** 2 % 19), shuffle=False)
    exclusions = tmp_path / "exclusions.tsv"
    exclusions.write_text("FID\tIID\n" + entries)
    destination = tmp_path / "result"
    with pytest.raises(ValueError, match=error):
        prepare_ldlc_pilot.prepare_tables(
            tmp_path / "ldlc.csv", tmp_path / "eligible.tsv", destination, 52, exclusions=exclusions
        )
    assert not destination.exists()


@pytest.mark.parametrize("header", ["#FID\tFID\tIID", "FID\t#FID\tIID"])
def test_reject_ambiguous_family_exclusions(tmp_path: Path, header: str) -> None:
    """Reject both family ID spellings together before selecting any participants."""
    write_inputs(tmp_path, variation=EXPLAINED_LDLC + (pl.col("index") ** 2 % 19), shuffle=False)
    exclusions = tmp_path / "exclusions.tsv"
    exclusions.write_text(f"{header}\nA\t0\t0003\n")
    destination = tmp_path / "result"
    with pytest.raises(ValueError, match="ambiguous family identifier"):
        prepare_ldlc_pilot.prepare_tables(
            tmp_path / "ldlc.csv", tmp_path / "eligible.tsv", destination, 36, exclusions=exclusions
        )
    assert not destination.exists()


def test_calendar_adulthood_keeps_the_continuous_age_covariate(tmp_path: Path) -> None:
    """Use the SQL decision on the 18th birthday and the original numeric test for legacy files."""
    write_inputs(tmp_path, variation=EXPLAINED_LDLC + (pl.col("index") ** 2 % 19), shuffle=False)
    measurements = tmp_path / "ldlc.csv"
    genetics = tmp_path / "eligible.tsv"
    # From 2001-03-01 to 2019-03-01 there are four leap days.
    birthday_age = 6574 / 365.2425
    assert birthday_age < 18
    clinical = pl.read_csv(measurements, schema_overrides={"person_id": pl.String}).with_columns(
        age_at_ldl=pl.when(pl.col("person_id") == "0003").then(birthday_age).otherwise(pl.col("age_at_ldl"))
    )
    clinical.write_csv(measurements)
    prepare_ldlc_pilot.prepare_tables(measurements, genetics, tmp_path / "legacy", 52)
    legacy = (tmp_path / "legacy/keep.tsv").read_text().splitlines()
    assert "0\t0003" not in legacy
    assert "0\t0004" in legacy

    # A conflicting FALSE on an otherwise eligible row must also take precedence.
    clinical.with_columns(
        adult_at_ldl=pl.when(pl.col("person_id") == "0004").then(pl.lit("FALSE")).otherwise(pl.lit("true"))
    ).write_csv(measurements)
    parsed = prepare_ldlc_pilot.read_measurements(measurements)
    assert parsed.filter(pl.col("person_id") == "0003").item(0, "age_at_ldl") == birthday_age
    prepare_ldlc_pilot.prepare_tables(measurements, genetics, tmp_path / "calendar", 52)
    calendar = (tmp_path / "calendar/keep.tsv").read_text().splitlines()
    assert "0\t0003" in calendar
    assert "0\t0004" not in calendar


@pytest.mark.parametrize("invalid", [None, "", "1", "0", "unknown", "true "])
def test_invalid_calendar_decision_rejects_entire_export(tmp_path: Path, invalid: str | None) -> None:
    """Reject invalid or missing calendar flags even for people outside the genetic intersection."""
    write_inputs(tmp_path, variation=EXPLAINED_LDLC + (pl.col("index") ** 2 % 19), shuffle=False)
    measurements = tmp_path / "ldlc.csv"
    clinical = pl.read_csv(measurements, schema_overrides={"person_id": pl.String})
    clinical.with_columns(
        adult_at_ldl=pl.when(pl.col("person_id") == "0002").then(pl.lit(invalid)).otherwise(pl.lit("TRUE"))
    ).write_csv(measurements)
    destination = tmp_path / "result"
    with pytest.raises(ValueError, match="adult_at_ldl"):
        prepare_ldlc_pilot.prepare_tables(measurements, tmp_path / "eligible.tsv", destination, 36)
    assert not destination.exists()


@pytest.mark.parametrize("header", ["adult_at_ldl,adult_at_ldl", "adult_at_ldl ", "ADULT_AT_LDL"])
def test_ambiguous_calendar_header_does_not_enable_legacy_mode(tmp_path: Path, header: str) -> None:
    """Reject duplicate or malformed calendar headers rather than silently changing eligibility."""
    measurements = tmp_path / "ldlc.csv"
    measurements.write_text(
        f"person_id,ldl_adjusted_mg_dl,age_at_ldl,sex_binary,{header}\n"
        "0001,100,18.2,0,TRUE" + ",FALSE" * header.count(",") + "\n"
    )
    with pytest.raises(ValueError, match="adult_at_ldl"):
        prepare_ldlc_pilot.read_measurements(measurements)
