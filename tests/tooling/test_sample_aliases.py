"""Check sample identities and selected columns before comparisons with REGENIE."""

from __future__ import annotations

import json
import typing

import pytest

from tests.tooling import test_paper_matrix as fixture
from tooling.benchmark import paper_matrix, regenie_step2
from tooling.workbench import demo, manifest, preflight, profile, trait_samples

if typing.TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def inputs(tmp_path: Path) -> Path:
    """Use one valid underscored family and preserve its exact LOCO column."""
    directory = tmp_path / "inputs"
    fixture.synthetic_inputs(directory)
    for name in ("synthetic.sample", "synthetic.loco", "phenotypes.tsv", "covariates.tsv"):
        path = directory / name
        path.write_text(path.read_text().replace("family0000", "private_family"))
    return directory


def validate_matrix(directory: Path, *, binary: bool) -> int:
    """Count samples in one paired comparison without launching either engine."""
    document = json.loads((directory / "inputs.json").read_text())
    mode = regenie_step2.AssociationMode.BINARY_SCORE if binary else regenie_step2.AssociationMode.QUANTITATIVE
    return paper_matrix.validate_inputs(
        paper_matrix.read_spec(document, directory, mode, directory / "out"),
        document=document,
        directory=directory,
        binary=binary,
        expected=demo.VARIANT_COUNT,
        chromosomes={"22"},
        digests={},
    )["analysis_samples"]


def select_samples(directory: Path, columns: tuple[str, ...] = ("age",)) -> int:
    """Count samples in the paired QT keep file."""
    selection = trait_samples.select_samples(
        directory / "synthetic.bgen",
        directory / "synthetic.sample",
        directory / "phenotypes.tsv",
        ("quantitative",),
        directory / "covariates.tsv",
        columns,
    )
    return len(selection.indices["quantitative"])


@pytest.mark.parametrize("table", ["phenotypes.tsv", "covariates.tsv"])
@pytest.mark.parametrize("extra", [False, True])
def test_paired_checks_reject_ambiguous_table_pairs(inputs: Path, table: str, *, extra: bool) -> None:
    path = inputs / table
    if extra:
        # A missing, unmatched extra row must not silently alias an existing row.
        missing = "NA\tNA" if table == "phenotypes.tsv" else "NA"
        with path.open("a") as output:
            output.write(f"private\tfamily_sample0000\t{missing}\n")
    else:
        path.write_text(path.read_text().replace("private_family\tsample0000", "private\tfamily_sample0000"))

    with pytest.raises(ValueError, match="aliases a different Oxford sample") as error:
        select_samples(inputs)
    assert "private" not in str(error.value)
    for binary in (False, True):
        with pytest.raises(ValueError, match="aliases a different Oxford sample"):
            validate_matrix(inputs, binary=binary)

    # The native reader still joins exact FID/IID pairs.
    job = json.loads((inputs / "quantitative.job.json").read_text())
    plan = manifest.parse_manifest(job)
    paths = preflight.input_paths(plan)
    alignment = preflight.validate_alignment(plan, paths, profile.read_header(paths["bgen"]))
    assert alignment.selected_sample_counts == {"quantitative": demo.SAMPLE_COUNT - int(not extra)}


def test_valid_underscore_and_unmatched_extra_pairs_are_allowed(inputs: Path) -> None:
    with (inputs / "phenotypes.tsv").open("a") as output:
        output.write("private\tfamily_other\t2\t1\n")
    with (inputs / "covariates.tsv").open("a") as output:
        output.write("private_family\tother\t26\n")
    assert select_samples(inputs) == demo.SAMPLE_COUNT
    assert validate_matrix(inputs, binary=False) == demo.SAMPLE_COUNT
    assert validate_matrix(inputs, binary=True) == demo.SAMPLE_COUNT


@pytest.mark.parametrize("name", ["quantitative", "binary", "Quantitative"])
def test_only_exactly_matching_selected_names_conflict(inputs: Path, name: str) -> None:
    """A covariate matching an unused trait or differing only in case remains available."""
    path = inputs / "covariates.tsv"
    rows = path.read_text().splitlines()
    rows[0] += f"\t{name}"
    rows[1:] = [f"{row}\t{index if index else 'NA'}" for index, row in enumerate(rows[1:])]
    path.write_text("\n".join(rows) + "\n")
    assert validate_matrix(inputs, binary=False) == select_samples(inputs) == demo.SAMPLE_COUNT

    columns = ("age", name)
    specification = inputs / "inputs.json"
    document = json.loads(specification.read_text())
    document["covariate_columns"] = columns
    specification.write_text(json.dumps(document))
    if name == "quantitative":
        with pytest.raises(ValueError, match="REGENIE drops covariates"):
            select_samples(inputs, columns)
    else:
        assert select_samples(inputs, columns) == demo.SAMPLE_COUNT - 1
    for binary in (False, True):
        if name == ("binary" if binary else "quantitative"):
            with pytest.raises(ValueError, match="REGENIE drops covariates"):
                validate_matrix(inputs, binary=binary)
        else:
            assert validate_matrix(inputs, binary=binary) == demo.SAMPLE_COUNT - 1


@pytest.mark.parametrize(
    "table",
    [
        'FID\tIID\t"trait"\nprivate\tperson\t1\n',
        'FID\tIID\ttrait\n"private"\tperson\t1\n',
        'FID\tIID\ttrait\nprivate\tperson\t"1"\n',
        "IID\tFID\ttrait\nperson\tprivate\t1\n",
        "trait\tFID\tIID\n1\tprivate\tperson\n",
        "\nFID\tIID\ttrait\nprivate\tperson\t1\n",
    ],
)
def test_native_only_table_conventions_rejected_for_comparison(tmp_path: Path, table: str) -> None:
    path = tmp_path / "table.tsv"
    path.write_text(table)
    assert preflight.read_selected_table(path, ("trait",), binary=False) == {
        profile.SampleIdentifier("private", "person"): (1.0,)
    }
    with pytest.raises(ValueError, match="REGENIE") as error:
        preflight.read_selected_table(path, ("trait",), binary=False, compare_with_regenie=True)
    assert "private" not in str(error.value)
