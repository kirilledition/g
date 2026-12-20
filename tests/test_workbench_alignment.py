"""Ordered sample identity across Workbench preflight and the native engine."""

from __future__ import annotations

import dataclasses
import json
import typing

import pytest

from tooling.workbench import demo, manifest, preflight, profile

if typing.TYPE_CHECKING:
    from pathlib import Path

SAMPLE_ROWS = ("Fäm 0005", "Hood 0007", "家族 個0002", "007 0003", "Hood 0004", "Fäm 0001", "Hood 0006", "Fäm 0008")
TRAITS = ("quantitative", "alternate", "replicate")


def test_native_complete_case_fingerprint() -> None:
    # Native InputFixture in crates/input/src/tests.rs selects Oxford positions 1 and 2.
    identifiers = tuple(profile.SampleIdentifier(f"family-{index}", f"individual-{index}") for index in range(1, 5))
    assert preflight.fingerprint_sample_set(identifiers, [1, 2]) == (
        "8ae279492f58b7edacc94e71cba156e754fe4efcd14e52be7ee8353cb6aa4181"
    )


@pytest.fixture
def cohort(tmp_path: Path) -> Path:
    """Give two traits the same mask and a third a different mask of equal size."""
    directory = tmp_path / "cohort"
    demo.create_demo_bundle(directory)
    sample = directory / "synthetic.sample"
    rows = sample.read_text(encoding="utf-8").splitlines()
    rows[2 : 2 + len(SAMPLE_ROWS)] = SAMPLE_ROWS
    sample.write_text("\n".join(rows) + "\n", encoding="utf-8")

    phenotypes = ["FID\tIID\treplicate\talternate\tquantitative"]
    covariates = ["FID\tIID\tage"]
    for index, row in enumerate(SAMPLE_ROWS):
        pair = row.replace(" ", "\t")
        quantitative = "NA" if index == 1 else str(index)
        replicate = "NA" if index == 1 else str(index + 10)
        alternate = "NA" if index == 2 else str(index)
        phenotypes.append(f"{pair}\t{replicate}\t{alternate}\t{quantitative}")
        if index != 4:
            age = "NA" if index == 6 else str(20 + index)
            covariates.append(f"{pair}\t{age}")
    (directory / "phenotypes.tsv").write_text("\n".join(phenotypes) + "\n", encoding="utf-8")
    (directory / "covariates.tsv").write_text("\n".join(covariates) + "\n", encoding="utf-8")
    keys = " ".join(row.replace(" ", "_") for row in SAMPLE_ROWS)
    (directory / "synthetic.loco").write_text(f"FID_IID {keys}\n22 0 0 0 0 0 0 0 0\n", encoding="utf-8")
    return directory


def align(directory: Path, covariate_columns: tuple[str, ...] = ("age",)) -> preflight.AlignmentReport:
    """Read the local tables with a common LOCO file and an explicit trait order."""
    job = manifest.load_manifest(demo.write_job(directory, manifest.TraitType.QUANTITATIVE))
    job = dataclasses.replace(
        job,
        analysis=dataclasses.replace(job.analysis, phenotype_columns=TRAITS, covariate_columns=covariate_columns),
        predictions=tuple(dataclasses.replace(job.predictions[0], phenotype=trait) for trait in TRAITS),
    )
    paths = preflight.input_paths(job)
    return preflight.validate_alignment(job, paths, profile.read_header(paths["bgen"]))


def test_native_ordered_membership_with_missing_covariates(cohort: Path) -> None:
    report = align(cohort)
    assert report.selected_sample_counts == dict.fromkeys(TRAITS, 5)
    fingerprints = report.selected_sample_fingerprints
    assert tuple(fingerprints) == TRAITS
    # Native run_manifest.json for the UTF-8 pairs at Oxford positions 0, 2, 3, 5 and 7.
    assert fingerprints["quantitative"] == "84a858cf45cc846fdd32c1274bf4f207829ed72d803dd4c1fccf493568c2432d"
    assert fingerprints["replicate"] == fingerprints["quantitative"]
    assert fingerprints["alternate"] != fingerprints["quantitative"]
    serialized = json.dumps(dataclasses.asdict(report), ensure_ascii=False)
    assert all(key not in serialized for row in SAMPLE_ROWS for key in row.split())


@pytest.mark.parametrize("columns", [("age", "sex"), ("sex", "age")])
def test_missing_covariate_never_hides_nonfinite_value(cohort: Path, columns: tuple[str, ...]) -> None:
    original = align(cohort)
    path = cohort / "covariates.tsv"
    header, *rows = path.read_text(encoding="utf-8").splitlines()
    expanded = [f"{header}\tsex", *(f"{row}\t{index % 2}" for index, row in enumerate(rows))]
    path.write_text("\n".join(expanded) + "\n", encoding="utf-8")
    assert align(cohort, columns) == original

    invalid = [f"{row}\tinf" if row.endswith("\tNA") else expanded[index] for index, row in enumerate(rows, start=1)]
    path.write_text("\n".join([expanded[0], *invalid]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        align(cohort, columns)


def test_reordering_tables_preserves_oxford_order(cohort: Path) -> None:
    original = align(cohort)
    for name in ("phenotypes.tsv", "covariates.tsv"):
        path = cohort / name
        header, *rows = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join([header, *reversed(rows)]) + "\n", encoding="utf-8")
    prediction = cohort / "synthetic.loco"
    header, values = prediction.read_text(encoding="utf-8").splitlines()
    keys = reversed(header.split()[1:])
    prediction.write_text(f"FID_IID {' '.join(keys)}\n{values}\n", encoding="utf-8")
    assert align(cohort) == original


@pytest.mark.parametrize("other_index", [1, 2], ids=["changed-indices", "changed-key-order"])
def test_reordering_oxford_samples_changes_fingerprint(cohort: Path, other_index: int) -> None:
    original = align(cohort)
    sample = cohort / "synthetic.sample"
    names, types, *rows = sample.read_text(encoding="utf-8").splitlines()
    rows[0], rows[other_index] = rows[other_index], rows[0]
    sample.write_text("\n".join([names, types, *rows]) + "\n", encoding="utf-8")
    moved = align(cohort)
    assert moved.selected_sample_counts == original.selected_sample_counts
    assert moved.selected_sample_fingerprints["quantitative"] != original.selected_sample_fingerprints["quantitative"]
