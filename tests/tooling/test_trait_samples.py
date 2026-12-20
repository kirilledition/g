"""Local QT masks and comparisons independent of any controlled data."""

from __future__ import annotations

import dataclasses
import json
import stat
import typing

import pytest

from tooling.workbench import demo, manifest, preflight, profile, trait_samples

if typing.TYPE_CHECKING:
    from pathlib import Path

TRAITS = ("first", "second", "third", "fourth")


def pair(index: int) -> str:
    return f"family{index:04d}\tsample{index:04d}"


@pytest.fixture
def panel(tmp_path: Path) -> list[str]:
    """Make wide tables with reversed rows and missing values, rows and covariates."""
    directory = tmp_path / "inputs"
    fixture = demo.create_demo_bundle(directory)
    phenotypes = directory / "phenotypes.tsv"
    covariates = directory / "covariates.tsv"
    with phenotypes.open("w") as table, covariates.open("w") as adjustments:
        table.write("FID\tIID\tfirst\tsecond\tthird\tfourth\n")
        adjustments.write("FID\tIID\tage\n")
        for index in reversed(range(demo.SAMPLE_COUNT)):
            if index != 2:
                first = "NA" if index == 3 else str(index)
                second = "NA" if index == 4 else str(index + 1)
                third = "NA" if index == 3 else str(index - 1)
                table.write(f"{pair(index)}\t{first}\t{second}\t{third}\t{index}\n")
            if index != 1:
                age = "NA" if index == 0 else str(index + 40)
                adjustments.write(f"{pair(index)}\t{age}\n")
    loco = directory / "synthetic.loco"
    (tmp_path / "predictions.list").write_text("".join(f"{name} {loco}\n" for name in TRAITS))
    document = json.loads(fixture.quantitative_manifest.read_text())
    document["analysis"]["phenotype_columns"] = list(TRAITS)
    document["inputs"]["pheno_file"] = demo.describe_file(phenotypes)
    document["inputs"]["covar_file"] = demo.describe_file(covariates)
    document["predictions"] = [{"phenotype": name, **demo.describe_file(loco)} for name in TRAITS]
    job = manifest.parse_manifest(document)
    paths = preflight.input_paths(job)
    report = preflight.validate_alignment(job, paths, profile.read_header(paths["bgen"]))
    (tmp_path / "alignment.json").write_text(json.dumps(dataclasses.asdict(report)))
    return [
        "--bgen",
        str(paths["bgen"]),
        "--sample",
        str(paths["sample"]),
        "--phenotypes",
        str(phenotypes),
        "--traits",
        *TRAITS,
        "--covariates",
        str(covariates),
        "--columns",
        "age",
        "--out",
        str(tmp_path / "result"),
    ]


@pytest.mark.parametrize("with_header", [False, True])
def test_ordered_keep_matches_preflight_and_regenie(tmp_path: Path, panel: list[str], *, with_header: bool) -> None:
    if with_header:
        panel.append("--ids-with-header")
    expected: dict[str, str] = {}
    for name, missing in zip(TRAITS, [3, 4, 3, None], strict=True):
        expected[name] = "\n".join(pair(index) for index in range(3, demo.SAMPLE_COUNT) if index != missing)
        path = tmp_path / f"{name}.regenie.ids"
        # REGENIE writes no final LF. --print-pheno adds a trait/NA prefix.
        path.write_text((f"{name}\tNA\n" if with_header else "") + expected[name])
        panel.extend(["--ids", name, str(path)])
    panel.extend(["--predictions", str(tmp_path / "predictions.list"), "--alignment", str(tmp_path / "alignment.json")])
    trait_samples.main(panel)
    directory = tmp_path / "result"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    for name in TRAITS:
        keep = directory / f"{name}.keep"
        assert stat.S_IMODE(keep.stat().st_mode) == 0o600
        assert keep.read_text() == expected[name] + "\n"
    text = (directory / "summary.json").read_text()
    assert "family000" not in text and "sample000" not in text
    summary = json.loads(text)
    assert summary["source_sample_count"] == 128
    assert summary["selected_sample_counts"] == {"first": 124, "second": 124, "third": 124, "fourth": 125}
    assert summary["groups"] == [["first", "third"], ["second"], ["fourth"]]
    assert summary["common_sample_count"] == 123
    assert summary["intersections"]["first"] == {"first": 124, "second": 123, "third": 124, "fourth": 124}
    assert summary["selected_sample_fingerprints"]["first"] != summary["selected_sample_fingerprints"]["second"]
    assert summary["checked"] == {"alignment": True, "predictions": True, "ids": True}


def test_one_trait_without_covariates_and_no_overwrite(tmp_path: Path, panel: list[str]) -> None:
    arguments = [*panel[: panel.index("--traits")], "--traits", "second", *panel[-2:]]
    trait_samples.main(arguments)
    directory = tmp_path / "result"
    report = json.loads((directory / "summary.json").read_text())
    assert report["selected_sample_counts"] == {"second": 126}
    assert report["groups"] == [["second"]]
    assert report["common_sample_count"] == 126
    assert not any(report["checked"].values())
    keep = directory / "second.keep"
    keep.write_text("protected")
    with pytest.raises(SystemExit):
        trait_samples.main(arguments)
    assert keep.read_text() == "protected"


@pytest.mark.parametrize(
    "mistake", ["permuted", "other-mask", "missing", "duplicate", "wrong-header", "extra", "short"]
)
def test_reject_bad_regenie_rosters(
    tmp_path: Path, panel: list[str], mistake: str, capsys: pytest.CaptureFixture[str]
) -> None:
    if mistake == "wrong-header":
        panel.append("--ids-with-header")
    for name, missing in zip(TRAITS, [3, 4, 3, None], strict=True):
        if name == "first" and mistake == "missing":
            continue
        rows = [pair(index) for index in range(3, 128) if index != missing]
        if name == "first":
            if mistake == "permuted":
                rows.reverse()
            elif mistake == "other-mask":
                rows[0] = pair(3)
            elif mistake == "short":
                rows.pop()
            elif mistake == "extra":
                rows.insert(0, "first\tNA")
            elif mistake == "wrong-header":
                rows.insert(0, "fourth\tNA")
        path = tmp_path / f"{name}.regenie.ids"
        path.write_text("\n".join(rows))
        panel.extend(["--ids", name, str(path)])
    if mistake == "duplicate":
        panel.extend(panel[-3:])
    with pytest.raises(SystemExit):
        trait_samples.main(panel)
    assert "sample000" not in capsys.readouterr().err
    assert not (tmp_path / "result").exists()


@pytest.mark.parametrize("value", ["-999", "-9", "NaN", "private_value"])
def test_reject_ambiguous_input_before_writing(
    tmp_path: Path, panel: list[str], value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "inputs/phenotypes.tsv"
    path.write_text(path.read_text().replace("\tNA\t", f"\t{value}\t", 1))
    with pytest.raises(SystemExit):
        trait_samples.main(panel)
    assert "private_value" not in capsys.readouterr().err
    assert not (tmp_path / "result").exists()


@pytest.mark.parametrize("mistake", ["fingerprint", "loco", "chromosomes", "mapping", "unsafe-name", "duplicate-trait"])
def test_reject_bad_comparison_inputs(tmp_path: Path, panel: list[str], mistake: str) -> None:
    alignment = tmp_path / "alignment.json"
    document = json.loads(alignment.read_text())
    predictions = tmp_path / "predictions.list"
    if mistake == "fingerprint":
        fingerprints = document["selected_sample_fingerprints"]
        fingerprints["first"] = fingerprints["second"]
    elif mistake == "chromosomes":
        document["prediction_chromosomes"]["first"] = ["1"]
    elif mistake == "loco":
        loco = tmp_path / "inputs/synthetic.loco"
        loco.write_text(loco.read_text().replace("family0005_sample0005", "absent_pair"))
    elif mistake == "mapping":
        predictions.write_text(predictions.read_text().splitlines()[0] + "\n")
    elif mistake == "unsafe-name":
        panel[panel.index("first")] = "../first"
    else:
        panel[panel.index("first")] = "second"
    alignment.write_text(json.dumps(document))
    panel.extend(["--predictions", str(predictions), "--alignment", str(alignment)])
    with pytest.raises(SystemExit):
        trait_samples.main(panel)
    assert not (tmp_path / "result").exists()
