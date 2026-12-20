"""Exercise the public 500-sample preparation with only the Step 1 process simulated."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tooling.benchmark import paper_matrix, prepare_open, regenie_step2

HEADER = "CHROM\tGENPOS\tID\tALLELE0\tALLELE1\n"
FIRST = "1\t1\tmog_0\tD\td\n"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def executable(tmp_path: Path) -> str:
    path = tmp_path / "regenie"
    path.write_bytes(b"Mock Step 1 executable")
    path.chmod(0o700)
    return str(path)


def mock_training(
    monkeypatch: pytest.MonkeyPatch,
    directory: Path,
    *,
    panel: bool = True,
    change: Path | None = None,
    invocation: int = 1,
    reuse_quantitative: bool = False,
) -> list[list[str]]:
    """Record real CLI arguments and emit small, finite LOCO tables in the original FAM order."""
    commands: list[list[str]] = []
    families = (prepare_open.SOURCE / "example_3chr.fam").read_text().splitlines()
    keys = ["_".join(row.split()[:2]) for row in families]
    assert len(keys) == 500

    def run(command: list[str], **options: object) -> subprocess.CompletedProcess[bytes]:
        commands.append(command.copy())
        assert command[command.index("--step") + 1] == "1"
        assert "--bgen" not in command and "--extract" not in command
        assert (directory / "panel/panel.json").is_file() is panel
        prefix = Path(command[command.index("--out") + 1])
        locus = Path(f"{prefix}_1.loco")
        with locus.open("x") as output:
            print("FID_IID", *keys, file=output)
            for chromosome in (1, 2, 3):
                print(chromosome, *range(len(commands), len(commands) + len(keys)), file=output)
        prediction = directory / "qt_1.loco" if reuse_quantitative else locus
        Path(f"{prefix}_pred.list").write_text(f"Y1 {prediction}\n")
        if change is not None and len(commands) == invocation:
            assert change.resolve().is_relative_to(directory.parent)
            content = change.read_bytes()
            change.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(prepare_open.subprocess, "run", run)
    return commands


@pytest.mark.parametrize(
    ("chromosome", "rows"),
    [
        ("1", (FIRST, "1\t2\tmog_1\tD\td\n")),
        ("2", ("2\t51\tinf_0\tD\td\n",)),
        ("3", ("3\t451\tnull_0\tD\td\n", "3\t500\tnull_49\tD\td\n")),
    ],
)
def test_panel_is_frozen_before_both_full_bed_fits(
    tmp_path: Path, executable: str, monkeypatch: pytest.MonkeyPatch, chromosome: str, rows: tuple[str, ...]
) -> None:
    directory = tmp_path / "inputs"
    keys = tmp_path / "requested.tsv"
    keys.write_text(HEADER + "".join(reversed(rows)))
    commands = mock_training(monkeypatch, directory)
    prepare_open.main(["--out", str(directory), "--regenie", executable, "--variant-keys", str(keys)])

    document = json.loads((directory / "inputs.json").read_text())
    panel = directory / "panel"
    receipt = directory / document["variant_panel"]
    assert receipt == panel / "panel.json"
    assert document["variant_panel_sha256"] == digest(receipt)
    assert (directory / "requested.keys.tsv").read_bytes() == keys.read_bytes()
    assert json.loads(receipt.read_text())["keys_sha256"] == digest(keys)
    assert (panel / "panel.keys.tsv").read_bytes() == (HEADER + "".join(rows)).encode()
    for kind in ("bgen", "sample"):
        path = directory / document[kind]
        assert path == panel / f"panel.{kind}"
        assert document[f"{kind}_sha256"] == digest(path)
    assert document["chromosomes"] == [chromosome]
    assert document["expected_variant_count"] == len(rows)
    assert document["sample_count"] == 500
    assert document["minimum_observed_mac"] == prepare_open.minimum_fixture_mac(panel / "panel.bgen")
    for suffix in ("bed", "bim", "fam"):
        name = f"example_3chr.{suffix}"
        local = directory / document["step1_source_files"][name]
        assert local == directory / "training" / name
        assert digest(local) == digest(prepare_open.SOURCE / name) == document["source_sha256"][name]

    history = directory / "step1-commands.json"
    entries = json.loads(history.read_text())
    assert document["step1_receipt_sha256"] == digest(history)
    assert [entry["trait"] for entry in entries] == ["qt", "bt"]
    for entry, command in zip(entries, commands, strict=True):
        assert entry["command"] == command and entry["return_code"] == 0
        assert Path(command[command.index("--bed") + 1]) == directory / "training/example_3chr"
        assert entry["inputs"]["step1_source_files"] == document["step1_source_files"]
        for field in ("variant_panel", "variant_panel_sha256", "expected_variant_count", "chromosomes", "sample_count"):
            assert entry["inputs"][field] == document[field]
        binary = entry["trait"] == "bt"
        modes = regenie_step2.AssociationMode
        mode = modes.BINARY_SCORE if binary else modes.QUANTITATIVE
        counts = paper_matrix.validate_inputs(
            paper_matrix.read_spec(document, directory, mode, tmp_path / "step2"),
            document=document,
            directory=directory,
            binary=binary,
            expected=len(rows),
            chromosomes={chromosome},
            digests={},
            strict=True,
        )
        assert counts["analysis_samples"] == 500


def test_shared_phenotype_name_cannot_reuse_qt_predictions_during_preparation(
    tmp_path: Path, executable: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "inputs"
    commands = mock_training(monkeypatch, directory, panel=False, reuse_quantitative=True)
    with pytest.raises(ValueError, match="--out"):
        prepare_open.prepare(directory, executable)
    assert len(commands) == 2
    assert not (directory / "inputs.json").exists()


@pytest.mark.parametrize(
    ("alteration", "reason"),
    [
        ("list", "--out"),
        ("loco", "--out"),
        ("symlink", "--out"),
        ("hardlink", "distinct Step 1"),
        ("shared_prefix", "distinct Step 1"),
    ],
)
def test_rehashed_wrong_outputs_stop_all_models_before_launch(
    tmp_path: Path, executable: str, monkeypatch: pytest.MonkeyPatch, alteration: str, reason: str
) -> None:
    directory = tmp_path / "inputs"
    mock_training(monkeypatch, directory, panel=False)
    path = prepare_open.prepare(directory, executable)
    document = json.loads(path.read_text())
    receipt = directory / "step1-commands.json"
    history = json.loads(receipt.read_text())
    quantitative = directory / "qt_1.loco"
    binary = directory / "bt_1.loco"
    predictions = directory / "bt_pred.list"
    if alteration in {"list", "shared_prefix"}:
        predictions = directory / "qt_pred.list"
        binary = quantitative
        if alteration == "shared_prefix":
            history[1]["command"][-1] = str(directory / "qt")
    elif alteration == "loco":
        predictions.write_text(f"Y1 {quantitative}\n")
        binary = quantitative
    else:
        binary.unlink()
        if alteration == "symlink":
            binary.symlink_to(quantitative)
        else:
            binary.hardlink_to(quantitative)
    for inputs in (history[1]["inputs"], document):
        inputs.update(
            bt_predictions=predictions.name,
            bt_predictions_sha256=digest(predictions),
            bt_loco_sha256=digest(binary),
        )
    receipt.write_text(json.dumps(history))
    document["step1_receipt_sha256"] = digest(receipt)
    path.write_text(json.dumps(document))
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["matrix", "--strict", "--inputs", str(path), "--out", str(output)])
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "run_cell", lambda cell: pytest.fail("Unexpected Step 2 launch"))
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    assert reason in report["evidence_error"]
    assert len(report["cells"]) == 9
    assert all(cell["status"] == "not_run" for cell in report["cells"])


def test_no_panel_keeps_the_public_example(tmp_path: Path, executable: str, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / "inputs"
    commands = mock_training(monkeypatch, directory, panel=False)
    document = json.loads(prepare_open.prepare(directory, executable).read_text())
    assert "variant_panel" not in document and "variant_panel_sha256" not in document
    assert document["expected_variant_count"] == document["sample_count"] == 500
    assert document["chromosomes"] == ["1", "2", "3"]
    assert directory / document["bgen"] == prepare_open.SOURCE / "example_3chr.bgen"
    assert len(commands) == 2
    for command in commands:
        assert Path(command[command.index("--bed") + 1]) == prepare_open.SOURCE / "example_3chr"


@pytest.mark.parametrize("rows", [FIRST + FIRST, FIRST.replace("D\td", "d\tD"), FIRST.replace("mog_0", "missing")])
def test_invalid_selection_blocks_both_fits(
    tmp_path: Path, executable: str, monkeypatch: pytest.MonkeyPatch, rows: str
) -> None:
    directory = tmp_path / "inputs"
    keys = tmp_path / "bad.tsv"
    keys.write_text(HEADER + rows)
    commands = mock_training(monkeypatch, directory)
    with pytest.raises(ValueError):
        prepare_open.prepare(directory, executable, variant_keys=keys)
    assert not commands and not (directory / "inputs.json").exists()


@pytest.mark.parametrize(
    ("target", "invocation"),
    [
        ("source/example_3chr.bgen", 1),
        ("inputs/training/example_3chr.bed", 2),
        ("inputs/panel/panel.bgen", 1),
        ("inputs/panel/panel.keys.tsv", 2),
        ("requested.tsv", 1),
        ("inputs/requested.keys.tsv", 2),
        ("inputs/qt_1.loco", 2),
    ],
)
def test_changed_input_during_training_prevents_manifest(
    tmp_path: Path, executable: str, monkeypatch: pytest.MonkeyPatch, target: str, invocation: int
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for name in prepare_open.SOURCE_DIGESTS:
        shutil.copyfile(prepare_open.SOURCE / name, source / name)
    monkeypatch.setattr(prepare_open, "SOURCE", source)
    directory = tmp_path / "inputs"
    keys = tmp_path / "requested.tsv"
    keys.write_text(HEADER + FIRST)
    commands = mock_training(monkeypatch, directory, change=tmp_path / target, invocation=invocation)
    with pytest.raises(ValueError):
        prepare_open.prepare(directory, executable, variant_keys=keys)
    assert len(commands) == invocation
    assert not (directory / "inputs.json").exists()
