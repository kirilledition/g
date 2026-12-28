"""Exercise matched commands, input preflight, and reporting without a GPU."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from tooling.benchmark import paper_matrix, prepare_open, regenie_step2
from tooling.workbench import demo, storage


def synthetic_inputs(root: Path) -> Path:
    demo.create_demo_bundle(root)
    quantitative = root / "synthetic.loco"
    binary = root / "binary.loco"
    binary.write_bytes(quantitative.read_bytes())
    (root / "quantitative.list").write_text(f"quantitative {quantitative}\n")
    (root / "binary.list").write_text(f"binary {binary}\n")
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
    assert len((output / "planned-commands.sh").read_text().splitlines()[2:]) == 9
    assert not (output / "commands.sh").read_text().split("set -eu", 1)[1].strip()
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


def test_firth_only_plan_adds_one_upstream_score_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = synthetic_inputs(tmp_path / "fixture")
    output = tmp_path / "plan"
    arguments = ["paper_matrix", "--inputs", str(inputs), "--out", str(output), "--plan-only", "--modes", "bt_firth"]
    monkeypatch.setattr(sys, "argv", arguments)
    assert paper_matrix.main() == 0
    cells = json.loads((output / "report.json").read_text())["cells"]
    assert [(cell["mode"], cell["implementation"]) for cell in cells] == [
        ("bt_score", "regenie_cpu"),
        ("bt_firth", "regenie_cpu"),
        ("bt_firth", "g_cpu"),
        ("bt_firth", "g_gpu"),
    ]
    assert len((output / "planned-commands.sh").read_text().splitlines()[2:]) == 4


@pytest.mark.parametrize("reuse", ["list", "loco", "hardlink"])
def test_unpinned_inputs_reject_shared_predictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reuse: str) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    root = path.parent
    if reuse == "list":
        document = json.loads(path.read_text())
        document.update(qt_column="binary", qt_predictions="binary.list")
        path.write_text(json.dumps(document))
    else:
        prediction = root / "synthetic.loco"
        if reuse == "hardlink":
            alias = root / "alias.loco"
            alias.hardlink_to(prediction)
            prediction = alias
        (root / "binary.list").write_text(f"binary {prediction}\n")
    output = tmp_path / "plan"
    arguments = ["matrix", "--inputs", str(path), "--out", str(output), "--plan-only", "--modes", "bt_score", "qt"]
    monkeypatch.setattr(sys, "argv", arguments)
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    assert "distinct Step 1 prediction lists and LOCO files" in report["evidence_error"]
    assert all(cell["status"] == "not_run" for cell in report["cells"])


@pytest.mark.parametrize("change", ["swap", "blank", "unrequested"])
def test_loco_physical_rows_match_requested_chromosomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    prediction = path.parent / "synthetic.loco"
    lines = prediction.read_text().splitlines()
    if change == "blank":
        lines.insert(22, "")
    elif change == "swap":
        lines[21], lines[22] = lines[22], lines[21]
    else:
        lines[1], lines[2] = lines[2], lines[1]
    prediction.write_text("\n".join(lines) + "\n")
    output = tmp_path / "plan"
    arguments = ["matrix", "--inputs", str(path), "--out", str(output), "--plan-only", "--modes", "qt"]
    monkeypatch.setattr(sys, "argv", arguments)
    assert paper_matrix.main() == int(change != "unrequested")
    report = json.loads((output / "report.json").read_text())
    if change != "unrequested":
        assert "LOCO chromosome 22 on line 23" in report["evidence_error"]


def test_bad_loco_keeps_failed_preflight_and_skipped_cells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    (path.parent / "quantitative.list").write_text("wrong missing.loco\n")
    output = tmp_path / "failed"
    monkeypatch.setattr(sys, "argv", ["paper_matrix", "--inputs", str(path), "--out", str(output), "--modes", "qt"])
    assert paper_matrix.main() == 1
    cells = json.loads((output / "report.json").read_text())["cells"]
    assert len(cells) == 3
    assert all(cell["status"] == "not_run" and "Input validation failed" in cell["reason"] for cell in cells)


def test_same_name_loco_swap_blocks_entire_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Require the trait-specific Step 1 digest even when both headers and all IDs match."""
    path = synthetic_inputs(tmp_path / "fixture")
    root = path.parent
    document = json.loads(path.read_text())
    for prefix, column, offset in (("qt", "quantitative", "0.25"), ("bt", "binary", "0.75")):
        phenotype = root / f"{prefix}.tsv"
        phenotype.write_text((root / "phenotypes.tsv").read_text().replace(column, "Y1", 1))
        document[f"{prefix}_phenotypes"] = phenotype.name
        document[f"{prefix}_column"] = "Y1"
        loco = root / f"{prefix}.loco"
        loco.write_text((root / "synthetic.loco").read_text().replace("22 0 ", f"22 {offset} "))
        document[f"{prefix}_loco_sha256"] = storage.file_digest(loco).sha256
        (root / document[f"{prefix}_predictions"]).write_text(f"Y1 {loco}\n")
    path.write_text(json.dumps(document))
    (root / "binary.list").write_text(f"Y1 {root / 'qt.loco'}\n")
    output = tmp_path / "failed"
    monkeypatch.setattr(sys, "argv", ["paper_matrix", "--inputs", str(path), "--out", str(output)])

    def forbidden_run(cell: paper_matrix.Cell) -> None:
        raise AssertionError(f"Unexpected execution of {cell.mode}")

    monkeypatch.setattr(paper_matrix, "run_cell", forbidden_run)
    assert paper_matrix.main() == 1
    cells = json.loads((output / "report.json").read_text())["cells"]
    assert len(cells) == 9
    assert all(cell["status"] == "not_run" and "bt_loco_sha256 mismatch" in cell["reason"] for cell in cells)


def test_loco_permutation_rejected_without_header_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    loco = path.parent / "synthetic.loco"
    document = json.loads(path.read_text())
    loco.write_text(loco.read_text().replace("22 0 0 ", "22 1 0 "))
    document["qt_loco_sha256"] = storage.file_digest(loco).sha256
    path.write_text(json.dumps(document))
    loco.write_text(loco.read_text().replace("22 1 0 ", "22 0 1 "))
    output = tmp_path / "failed"
    arguments = ["paper_matrix", "--inputs", str(path), "--out", str(output), "--plan-only", "--modes", "qt"]
    monkeypatch.setattr(sys, "argv", arguments)
    assert paper_matrix.main() == 1
    assert "qt_loco_sha256 mismatch" in (output / "report.md").read_text()


def test_score_scan_supplied_to_firth_and_skip_excluded_from_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    output = tmp_path / "results"
    arguments = ["paper_matrix", "--inputs", str(path), "--out", str(output), "--skip-gpu"]
    monkeypatch.setattr(sys, "argv", [*arguments, "--modes", "bt_firth", "bt_score"])
    observed: list[Path | None] = []

    def successful_run(cell: paper_matrix.Cell) -> None:
        cell.return_code = 0
        cell.status = paper_matrix.Status.PASSED

    def record_comparison(*, upstream_score_table: Path | None, **options: object) -> dict[str, object]:
        observed.append(upstream_score_table)
        assert "association_binary.regenie" in str(options["upstream_table"])
        return {"status": "passed"}

    monkeypatch.setattr(paper_matrix, "run_cell", successful_run)
    monkeypatch.setattr(paper_matrix, "inspect_output", lambda cell, trait, expected: None)
    monkeypatch.setattr("tooling.benchmark.paper_parity.compare_outputs", record_comparison)
    assert paper_matrix.main() == 0
    assert observed == [None, output / "bt_score/regenie_cpu/association_binary.regenie"]
    assert len((output / "commands.sh").read_text().splitlines()[2:]) == 4
    assert "g_gpu" not in (output / "commands.sh").read_text()
    assert "g_gpu" in (output / "planned-commands.sh").read_text()


def test_incomplete_second_spec_leaves_skip_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    document = json.loads(path.read_text())
    del document["bt_predictions"]
    path.write_text(json.dumps(document))
    output = tmp_path / "failed"
    monkeypatch.setattr(sys, "argv", ["paper_matrix", "--inputs", str(path), "--out", str(output), "--plan-only"])
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    assert len(report["cells"]) == 9
    assert all(row["status"] == "not_run" and "bt_predictions" in row["reason"] for row in report["cells"])


@pytest.mark.parametrize("change", ["step1_executable", "qt_loco", "qt_predictions"])
def test_frozen_receipt_detects_rehashed_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    document = json.loads(path.read_text())
    document.update(source_sha256={"synthetic": "a" * 64}, step1_executable_sha256="b" * 64, sample_count=128)
    for name in ("qt_phenotypes", "qt_predictions", "covariates", "sample", "bgen"):
        document[f"{name}_sha256"] = storage.file_digest(path.parent / document[name]).sha256
    document["qt_loco_sha256"] = storage.file_digest(path.parent / "synthetic.loco").sha256
    receipt = path.parent / "step1-commands.json"
    receipt.write_text(json.dumps([{"trait": "qt", "return_code": 0, "inputs": document}]))
    document["step1_receipt_sha256"] = storage.file_digest(receipt).sha256
    path.write_text(json.dumps(document))
    arguments = ["paper_matrix", "--inputs", str(path), "--modes", "qt", "--plan-only", "--out"]
    monkeypatch.setattr(sys, "argv", [*arguments, str(tmp_path / "good")])
    assert paper_matrix.main() == 0
    if change == "step1_executable":
        document["step1_executable_sha256"] = "c" * 64
    else:
        changed = path.parent / ("synthetic.loco" if change == "qt_loco" else document["qt_predictions"])
        changed.write_text(changed.read_text().replace(" ", "  ", 1))
        document[f"{change}_sha256"] = storage.file_digest(changed).sha256
    path.write_text(json.dumps(document))
    monkeypatch.setattr(sys, "argv", [*arguments, str(tmp_path / "changed")])
    assert paper_matrix.main() == 1
    assert "Step 1 receipt does not match" in (tmp_path / "changed/report.md").read_text()


def test_inputs_changed_during_step2_block_numerical_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    output = tmp_path / "results"
    arguments = ["paper_matrix", "--inputs", str(path), "--out", str(output), "--skip-gpu"]
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(paper_matrix, "environment", lambda *arguments: {})

    def successful_run(cell: paper_matrix.Cell) -> None:
        cell.return_code = 0
        cell.status = paper_matrix.Status.PASSED
        if (
            cell.mode == regenie_step2.AssociationMode.BINARY_FIRTH
            and cell.implementation == paper_matrix.Implementation.CPU
        ):
            (path.parent / "synthetic.loco").write_text("replaced after the final launch")

    monkeypatch.setattr(paper_matrix, "run_cell", successful_run)
    monkeypatch.setattr(paper_matrix, "inspect_output", lambda *arguments: None)
    monkeypatch.setattr(paper_matrix, "compare", lambda *args, **kwargs: pytest.fail("Inputs were altered"))
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    assert "Input changed after preflight" in report["evidence_error"]
    assert all(cell["comparison"]["status"] == "not_run" for cell in report["cells"])


@pytest.fixture
def public_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Simulate the upstream command while using the real, pinned Oxford and FAM identities."""
    families = (prepare_open.SOURCE / "example_3chr.fam").read_text().splitlines()
    keys = ["_".join(row.split()[:2]) for row in families]

    def train(command: list[str], **options: object) -> subprocess.CompletedProcess[bytes]:
        prefix = Path(command[command.index("--out") + 1])
        prediction = Path(f"{prefix}_1.loco")
        with prediction.open("x") as output:
            print("FID_IID", *keys, file=output)
            for chromosome in (1, 2, 3):
                print(chromosome, *range(len(keys)), file=output)
        Path(f"{prefix}_pred.list").write_text(f"Y1 {prediction}\n")
        return subprocess.CompletedProcess(command, 0)

    with monkeypatch.context() as training:
        training.setattr(prepare_open.subprocess, "run", train)
        return prepare_open.prepare(tmp_path / "inputs", sys.executable)


@pytest.mark.parametrize("change", ["none", "command", "sample_order", "reuse"])
def test_public_receipt_verifies_model_and_order_even_when_manifest_is_rehashed(
    tmp_path: Path, public_inputs: Path, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = public_inputs.parent
    document = json.loads(public_inputs.read_text())
    receipt = directory / "step1-commands.json"
    history = json.loads(receipt.read_text())
    if change == "command":
        history[1]["command"].remove("--cc12")
    if change == "sample_order":
        sample = directory / "reordered.sample"
        rows = Path(document["sample"]).read_text().splitlines()
        rows[2], rows[3] = rows[3], rows[2]
        sample.write_text("\n".join(rows) + "\n")
        document["sample"] = str(sample)
        for record in (document, history[0]["inputs"], history[1]["inputs"]):
            record["sample_sha256"] = storage.file_digest(sample).sha256
    if change == "reuse":
        predictions = directory / document["bt_predictions"]
        predictions.write_text(f"Y1 {directory / 'qt_1.loco'}\n")
        for record in (document, history[1]["inputs"]):
            record["bt_predictions_sha256"] = storage.file_digest(predictions).sha256
            record["bt_loco_sha256"] = document["qt_loco_sha256"]
    receipt.write_text(json.dumps(history))
    document["step1_receipt_sha256"] = storage.file_digest(receipt).sha256
    public_inputs.write_text(json.dumps(document))
    output = tmp_path / "plan"
    monkeypatch.setattr(paper_matrix, "environment", lambda *arguments: {})
    monkeypatch.setattr(sys, "argv", ["matrix", "--inputs", str(public_inputs), "--out", str(output), "--plan-only"])
    assert paper_matrix.main() == int(change != "none")
    report = json.loads((output / "report.json").read_text())
    reasons = {"none": "", "command": "Step 1 command", "sample_order": "sample order", "reuse": "--out"}
    assert reasons[change] in report["evidence_error"]
    assert bool(report["evidence_error"]) == (change != "none")
