"""Exercise the public 500-sample preparation with only the Step 1 process simulated."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tooling.benchmark import info_panel, paper_matrix, prepare_open, regenie_step2, variant_panel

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


@pytest.fixture
def selected_keys(tmp_path: Path) -> Path:
    """Produce a real selection receipt from synthetic INFO on the public 500-row fixture."""
    source = prepare_open.SOURCE / "example_3chr.bgen"
    quality = tmp_path / "quality.tsv"
    with source.with_suffix(".bim").open() as variants, quality.open("x") as output:
        output.write(HEADER.rstrip("\n") + "\tINFO\n")
        for line in variants:
            chromosome, identifier, _, position, first, second = line.split()
            score = "1" if identifier == "mog_0" else "0"
            print(chromosome, position, identifier, first, second, score, sep="\t", file=output)
    selection = tmp_path / "selection"
    info_panel.select_keys(
        source, [info_panel.QualitySource("Y1", source.with_suffix(".fam"), quality)], 0.9, selection
    )
    keys = selection / "selected.keys.tsv"
    assert keys.read_text() == HEADER + FIRST
    return keys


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
    keys.with_name("selection.json").write_text("unrelated file")
    commands = mock_training(monkeypatch, directory)
    prepare_open.main(["--out", str(directory), "--regenie", executable, "--variant-keys", str(keys)])

    document = json.loads((directory / "inputs.json").read_text())
    panel = directory / "panel"
    receipt = directory / document["variant_panel"]
    assert receipt == panel / "panel.json"
    assert document["variant_panel_sha256"] == digest(receipt)
    assert (directory / "requested.keys.tsv").read_bytes() == keys.read_bytes()
    assert json.loads(receipt.read_text())["keys_sha256"] == digest(keys)
    assert variant_panel.read_receipt(receipt).schema_version == 1
    assert not (directory / "selection.json").exists() and not (panel / "selection.json").exists()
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


def test_pinned_selection_is_bound_to_both_fits(
    tmp_path: Path, executable: str, selected_keys: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Carry the INFO receipt from the key list through both Step 1 records and strict Step 2 validation."""
    directory = tmp_path / "inputs"
    commands = mock_training(monkeypatch, directory)
    original = selected_keys.with_name("selection.json")
    expected = digest(original)
    prepare_open.main(
        [
            "--out",
            str(directory),
            "--regenie",
            executable,
            "--variant-keys",
            str(selected_keys),
            "--selection-sha256",
            expected,
        ]
    )
    assert len(commands) == 2
    document = json.loads((directory / "inputs.json").read_text())
    receipt = directory / document["variant_panel"]
    assert document["variant_panel_sha256"] == digest(receipt)
    assert digest(directory / "selection.json") == digest(receipt.with_name("selection.json")) == expected
    original.unlink()
    panel = variant_panel.read_receipt(receipt)
    assert panel.schema_version == 3 and panel.selection_sha256 == expected
    assert panel.keys_sha256 == digest(selected_keys) == digest(directory / "requested.keys.tsv")
    entries = json.loads((directory / "step1-commands.json").read_text())
    assert [entry["trait"] for entry in entries] == ["qt", "bt"]
    for entry in entries:
        assert entry["inputs"]["variant_panel_sha256"] == digest(receipt)
        binary = entry["trait"] == "bt"
        modes = regenie_step2.AssociationMode
        mode = modes.BINARY_SCORE if binary else modes.QUANTITATIVE
        counts = paper_matrix.validate_inputs(
            paper_matrix.read_spec(document, directory, mode, tmp_path / "step2"),
            document=document,
            directory=directory,
            binary=binary,
            expected=1,
            chromosomes={"1"},
            digests={},
            strict=True,
        )
        assert counts["analysis_samples"] == 500


@pytest.mark.parametrize(
    "options",
    [
        ["--selection-sha256", "a" * 64],
        ["--variant-keys", "keys.tsv", "--selection-sha256", "a" * 64, "--selection-sha256", "a" * 64],
        ["--variant-keys", "keys.tsv", "--selection-sha256", "wrong"],
    ],
)
def test_invalid_selection_arguments_stop_before_preparation(
    tmp_path: Path, executable: str, options: list[str]
) -> None:
    """Reject unpaired, repeated and malformed pins without creating the output directory."""
    directory = tmp_path / "inputs"
    with pytest.raises(SystemExit) as error:
        prepare_open.main(["--out", str(directory), "--regenie", executable, *options])
    assert error.value.code == 2
    assert not directory.exists()


def test_selection_requires_keys_in_python_api(tmp_path: Path, executable: str) -> None:
    """Direct callers cannot silently drop an explicit selection receipt."""
    with pytest.raises(ValueError, match="requires --variant-keys"):
        prepare_open.prepare(tmp_path / "inputs", executable, selection_sha256="a" * 64)


@pytest.mark.parametrize(
    ("change", "reason"),
    [("missing", r"selection\.json"), ("digest", "Selection receipt SHA-256"), ("different_keys", "selected sites")],
)
def test_unverified_selection_stops_before_training(
    tmp_path: Path, executable: str, selected_keys: Path, monkeypatch: pytest.MonkeyPatch, change: str, reason: str
) -> None:
    """Require a matching source receipt and exact selected key content before either fit."""
    directory = tmp_path / "inputs"
    commands = mock_training(monkeypatch, directory)
    original = selected_keys.with_name("selection.json")
    expected = digest(original)
    if change == "missing":
        original.unlink()
    elif change == "digest":
        original.write_bytes(original.read_bytes() + b" ")
    else:
        selected_keys.write_text(HEADER + "1\t2\tmog_1\tD\td\n")
    with pytest.raises(ValueError, match=reason):
        prepare_open.prepare(directory, executable, variant_keys=selected_keys, selection_sha256=expected)
    assert not commands and not (directory / "inputs.json").exists()


@pytest.mark.parametrize(
    ("target", "invocation"),
    [("selection/selection.json", 1), ("inputs/selection.json", 2), ("inputs/panel/selection.json", 2)],
)
def test_changed_selection_during_training_prevents_manifest(
    tmp_path: Path, executable: str, selected_keys: Path, monkeypatch: pytest.MonkeyPatch, target: str, invocation: int
) -> None:
    """Check the external selection, staging copy and final panel receipt during training."""
    directory = tmp_path / "inputs"
    commands = mock_training(monkeypatch, directory, change=tmp_path / target, invocation=invocation)
    with pytest.raises(ValueError, match=r"Unexpected input content: selection\.json"):
        prepare_open.prepare(
            directory,
            executable,
            variant_keys=selected_keys,
            selection_sha256=digest(selected_keys.with_name("selection.json")),
        )
    assert len(commands) == invocation and not (directory / "inputs.json").exists()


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
