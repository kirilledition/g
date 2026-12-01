"""Exercise matched commands, input preflight, and reporting without a GPU."""

from __future__ import annotations

import json
import sys
import tomllib
import typing
from pathlib import Path

from tooling.benchmark import paper_matrix, regenie_step2
from tooling.workbench import demo

if typing.TYPE_CHECKING:
    import pytest


def synthetic_inputs(root: Path) -> Path:
    demo.create_demo_bundle(root)
    for trait in ("binary", "quantitative"):
        (root / f"{trait}.list").write_text(f"{trait} {root / 'synthetic.loco'}\n")
    path = root / "inputs.json"
    path.write_text(
        json.dumps(
            {
                "dataset": "synthetic alignment test",
                "bgen": "synthetic.bgen",
                "sample": "synthetic.sample",
                "covariates": "covariates.tsv",
                "covariate_columns": ["age"],
                "chromosomes": ["22"],
                "expected_variant_count": 32,
                "qt_phenotypes": "phenotypes.tsv",
                "qt_column": "quantitative",
                "qt_predictions": "quantitative.list",
                "bt_phenotypes": "phenotypes.tsv",
                "bt_column": "binary",
                "bt_predictions": "binary.list",
            }
        )
    )
    return path


def test_plans_all_nine_commands_and_separates_binary_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = synthetic_inputs(tmp_path / "fixture")
    output = tmp_path / "plan"
    monkeypatch.setattr(sys, "argv", ["paper_matrix", "--inputs", str(inputs), "--out", str(output), "--plan-only"])
    assert paper_matrix.main() == 0
    report = json.loads((output / "report.json").read_text())
    assert len(report["cells"]) == 9
    assert all(row["status"] == "not_run" and row["seconds"] is None for row in report["cells"])
    assert report["sample_counts"]["bt"]["cases"] + report["sample_counts"]["bt"]["controls"] == 128
    for row in report["cells"]:
        mode = regenie_step2.AssociationMode(row["mode"])
        if row["implementation"] == "regenie_cpu":
            command = row["command"]
            for flag in ("--firth", "--approx", "--pThresh"):
                assert (flag in command) == (mode == regenie_step2.AssociationMode.BINARY_FIRTH)
            assert ("--cc12" in command) == (mode != regenie_step2.AssociationMode.QUANTITATIVE)
            assert "--firth-se" not in command
            assert command[command.index("--minMAC") + 1] == "0.5"
            continue
        config = tomllib.loads(Path(row["command"][-1]).read_text())
        assert config["compute"]["device"] == row["implementation"].split("_")[1]
        if mode == regenie_step2.AssociationMode.BINARY_SCORE:
            assert config["binary"]["fallback_method"] == "score_only"
        elif mode == regenie_step2.AssociationMode.BINARY_FIRTH:
            assert config["binary"] == {"fallback_method": "firth_approximate", "p_threshold": 0.05, "firth_se": False}
        else:
            assert "binary" not in config


def test_bad_loco_keeps_failed_preflight_and_skipped_cells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    (path.parent / "quantitative.list").write_text("wrong missing.loco\n")
    output = tmp_path / "failed"
    monkeypatch.setattr(sys, "argv", ["paper_matrix", "--inputs", str(path), "--out", str(output), "--modes", "qt"])
    assert paper_matrix.main() == 1
    cells = json.loads((output / "report.json").read_text())["cells"]
    assert len(cells) == 3
    assert all(cell["status"] == "not_run" and "Input validation failed" in cell["reason"] for cell in cells)
