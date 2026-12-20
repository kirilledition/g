"""Exercise matched commands, input preflight, and reporting without a GPU."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import sys
import tomllib
import zlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet
import pytest

from tooling.benchmark import info_panel, paper_matrix, regenie_step2, variant_panel
from tooling.workbench import association_rows, demo, manifest, outputs, preflight, storage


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


def test_bad_loco_keeps_failed_preflight_and_skipped_cells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    (path.parent / "quantitative.list").write_text("wrong missing.loco\n")
    output = tmp_path / "failed"
    monkeypatch.setattr(sys, "argv", ["paper_matrix", "--inputs", str(path), "--out", str(output), "--modes", "qt"])
    assert paper_matrix.main() == 1
    cells = json.loads((output / "report.json").read_text())["cells"]
    assert len(cells) == 3
    assert all(cell["status"] == "not_run" and "Input validation failed" in cell["reason"] for cell in cells)


@pytest.mark.parametrize("defect", ["sparse", "swapped", "blank", "undeclared"])
def test_matrix_blocks_loco_order_or_chromosome_mismatch_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    loco = path.parent / "synthetic.loco"
    lines = loco.read_text().splitlines()
    if defect == "sparse":
        lines = [lines[0], lines[22]]
    elif defect == "swapped":
        lines[21], lines[22] = lines[22], lines[21]
    elif defect == "blank":
        lines.insert(22, "")
    else:
        document = json.loads(path.read_text())
        document["chromosomes"] = ["1"]
        path.write_text(json.dumps(document))
        lines = lines[:2]
    loco.write_text("\n".join(lines) + "\n")
    output = tmp_path / "failed"
    monkeypatch.setattr(sys, "argv", ["matrix", "--inputs", str(path), "--out", str(output), "--modes", "qt"])
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "run_cell", lambda cell: pytest.fail("Invalid LOCO reached execution"))
    assert paper_matrix.main() == 1
    cells = json.loads((output / "report.json").read_text())["cells"]
    assert len(cells) == 3
    assert all(cell["status"] == "not_run" and "Input validation failed" in cell["reason"] for cell in cells)


@pytest.mark.parametrize(
    ("separator", "expected_exit"),
    [("\t", 0), ("\v", 1), ("\u00a0", 1), ("\f", 0), ("\r", 0), ("\n", 1)],
)
def test_paper_preflight_matches_native_prediction_list_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, separator: str, expected_exit: int
) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    prediction = path.parent / "quantitative.list"
    prediction.write_bytes(f"quantitative{separator}{path.parent / 'synthetic.loco'}\r\n".encode())
    output = tmp_path / "plan"
    monkeypatch.setattr(sys, "argv", ["paper_matrix", "--inputs", str(path), "--out", str(output), "--plan-only"])
    assert paper_matrix.main() == expected_exit
    if expected_exit:
        cells = json.loads((output / "report.json").read_text())["cells"]
        assert all(cell["status"] == "not_run" and "Input validation failed" in cell["reason"] for cell in cells)


def test_paper_preflight_omits_invalid_measurement_from_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    predictions = path.parent / "synthetic.loco"
    predictions.write_text(predictions.read_text().replace("22 0 ", "22 sensitive-token "))
    output = tmp_path / "plan"
    monkeypatch.setattr(sys, "argv", ["paper_matrix", "--inputs", str(path), "--out", str(output), "--plan-only"])
    assert paper_matrix.main() == 1
    for name in ("report.json", "report.md"):
        content = (output / name).read_text()
        assert "malformed" in content
        assert "sensitive-token" not in content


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


@pytest.mark.parametrize("scratch_name", ["", "absent", "file"])
def test_invalid_parity_scratch_blocks_matrix_before_reading_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], scratch_name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "file").touch()
    arguments = ["matrix", "--inputs", "unread.json", "--out", "results", "--parity-scratch", scratch_name]
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(SystemExit) as error:
        paper_matrix.main()
    assert error.value.code == 2
    assert "--parity-scratch" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("scratch_name", [None, "private scratch"])
def test_score_scan_supplied_to_firth_and_skip_excluded_from_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scratch_name: str | None
) -> None:
    path = synthetic_inputs(tmp_path / "fixture")
    output = tmp_path / "results"
    arguments = ["paper_matrix", "--inputs", str(path), "--out", str(output), "--skip-gpu"]
    scratch = None
    if scratch_name is not None:
        monkeypatch.chdir(tmp_path)
        scratch = tmp_path / scratch_name
        scratch.mkdir()
        arguments.extend(["--parity-scratch", scratch_name])
    monkeypatch.setattr(sys, "argv", [*arguments, "--modes", "bt_firth", "bt_score"])
    observed: list[Path | None] = []

    def successful_run(cell: paper_matrix.Cell) -> None:
        cell.return_code = 0
        cell.status = paper_matrix.Status.PASSED

    def record_comparison(*, upstream_score_table: Path | None, **options: object) -> dict[str, object]:
        observed.append(upstream_score_table)
        assert options["parity_scratch"] == scratch
        assert options["strict"] is False
        assert "association_binary.regenie" in str(options["upstream_table"])
        return {"status": "passed"}

    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "run_cell", successful_run)
    monkeypatch.setattr(paper_matrix, "inspect_output", lambda cell, trait, expected: None)
    monkeypatch.setattr("tooling.benchmark.paper_parity.compare_outputs", record_comparison)
    assert paper_matrix.main() == 0
    assert observed == [None, output / "bt_score/regenie_cpu/association_binary.regenie"]
    report = json.loads((output / "report.json").read_text())
    assert report.get("parity_storage") == ("sqlite" if scratch else None)
    assert ("SQLite" in (output / "report.md").read_text()) == (scratch is not None)
    assert all("--parity-scratch" not in cell["command"] for cell in report["cells"])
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


def test_frozen_receipt_detects_changed_model_on_identical_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    document["step1_executable_sha256"] = "c" * 64
    path.write_text(json.dumps(document))
    monkeypatch.setattr(sys, "argv", [*arguments, str(tmp_path / "changed")])
    assert paper_matrix.main() == 1
    assert "Step 1 receipt does not match" in (tmp_path / "changed/report.md").read_text()


def test_matrix_blocks_split_chromosome_without_panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = synthetic_inputs(tmp_path / "fixture")
    source = inputs.parent / "synthetic.bgen"
    record = demo.encode_variant(1)
    edited = record.replace(demo.encode_short_text("22"), demo.encode_short_text("21"), 1)
    source.write_bytes(source.read_bytes().replace(record, edited, 1))
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["matrix", "--inputs", str(inputs), "--out", str(output)])
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "run_cell", lambda cell: pytest.fail("Split chromosome passed preflight"))
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    assert "disjoint blocks" in report["evidence_error"]
    assert all(cell["status"] == "not_run" for cell in report["cells"])


def panel_inputs(root: Path, *, pin_selection: bool = False) -> Path:
    """Prepare the even sites from an INFO selection or a reverse-order key request."""
    path = synthetic_inputs(root)
    selected = range(0, demo.VARIANT_COUNT, 2)
    options: list[str] = []
    if pin_selection:
        table = root / "quality.tsv"
        table.write_text(
            "CHROM\tGENPOS\tID\tALLELE0\tALLELE1\tINFO\n"
            + "".join(
                f"22\t{100_000 + index}\tsynthetic_{index:04d}\tA\tG\t{int(index in selected)}\n"
                for index in range(demo.VARIANT_COUNT)
            )
        )
        source = info_panel.QualitySource("qt", root / "synthetic.sample", table)
        info_panel.select_keys(root / "synthetic.bgen", [source], 0.9, root / "selection")
        requested = root / "selection/selected.keys.tsv"
        options = ["--selection-sha256", storage.file_digest(root / "selection/selection.json").sha256]
    else:
        requested = root / "requested.tsv"
        requested.write_text(
            "CHROM\tGENPOS\tID\tALLELE0\tALLELE1\n"
            + "".join(f"22\t{100_000 + index}\tsynthetic_{index:04d}\tA\tG\n" for index in reversed(selected))
        )
    panel = root / "panel"
    variant_panel.main(
        [
            "--bgen",
            str(root / "synthetic.bgen"),
            "--sample",
            str(root / "synthetic.sample"),
            "--keys",
            str(requested),
            *options,
            "--out",
            str(panel),
        ]
    )
    document = json.loads(path.read_text())
    document.update(
        bgen="panel/panel.bgen",
        sample="panel/panel.sample",
        expected_variant_count=len(selected),
        variant_panel="panel/panel.json",
        variant_panel_sha256=storage.file_digest(panel / "panel.json").sha256,
    )
    path.write_text(json.dumps(document))
    return path


def test_variant_panel_pins_full_cohort_before_trait_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = panel_inputs(tmp_path / "fixture")
    phenotypes = path.parent / "phenotypes.tsv"
    phenotypes.write_text("".join(phenotypes.read_text().splitlines(keepends=True)[:-1]))
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["matrix", "--inputs", str(path), "--out", str(output), "--plan-only"])
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    assert paper_matrix.main() == 0
    report = json.loads((output / "report.json").read_text())
    for counts in report["sample_counts"].values():
        assert counts["source_samples"] == demo.SAMPLE_COUNT
        assert counts["analysis_samples"] == demo.SAMPLE_COUNT - 1
    for filename in ("panel.json", "panel.keys.tsv", "panel.bgen", "panel.sample"):
        source = path.parent / "panel" / filename
        assert report["input_sha256"][str(source)] == storage.file_digest(source).sha256


@pytest.mark.parametrize(
    ("alteration", "reason"),
    [
        ("variant_panel", "both variant_panel"),
        ("variant_panel_sha256", "both variant_panel"),
        ("receipt", "variant_panel_sha256 mismatch"),
        ("bgen_sha256", "bgen_sha256 mismatch"),
        ("sample_sha256", "sample_sha256 mismatch"),
        ("sample_count", "sample_count"),
        ("expected_variant_count", "expected_variant_count"),
        ("chromosomes", "chromosomes"),
        ("keys", "ordered_keys_sha256"),
        ("rehashed_keys", "Physical BGEN keys"),
        ("missing_keys", "panel.keys.tsv"),
        ("index", ".bgi"),
    ],
)
def test_invalid_variant_panel_blocks_all_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alteration: str, reason: str
) -> None:
    path = panel_inputs(tmp_path / "fixture")
    document = json.loads(path.read_text())
    receipt = path.parent / document["variant_panel"]
    keys = receipt.with_name("panel.keys.tsv")
    if alteration in {"variant_panel", "variant_panel_sha256"}:
        del document[alteration]
    elif alteration == "receipt":
        receipt.write_text(receipt.read_text() + "\n")
    elif alteration == "keys":
        keys.write_bytes((path.parent / "requested.tsv").read_bytes())
    elif alteration == "missing_keys":
        keys.unlink()
    elif alteration == "index":
        receipt.with_name("panel.bgen.bgi").touch()
    else:
        payload = json.loads(receipt.read_text())
        if alteration == "rehashed_keys":
            keys.write_bytes((path.parent / "requested.tsv").read_bytes())
            payload["ordered_keys_sha256"] = storage.file_digest(keys).sha256
        elif alteration == "chromosomes":
            payload[alteration] = ["21"]
        elif alteration.endswith("_count"):
            payload[alteration] -= 1
        else:
            payload[alteration] = "a" * 64
        receipt.write_text(json.dumps(payload))
        document["variant_panel_sha256"] = storage.file_digest(receipt).sha256
    path.write_text(json.dumps(document))
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["matrix", "--inputs", str(path), "--out", str(output)])
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "run_cell", lambda cell: pytest.fail("Invalid panel passed preflight"))
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    assert reason in report["evidence_error"]
    assert all(cell["status"] == "not_run" for cell in report["cells"])


def strict_inputs(root: Path, *, panel: bool = False, pin_selection: bool = False) -> Path:
    """Create a pinned fixture with ordered FAM identities and a synthetic Step 1 receipt."""
    path = panel_inputs(root, pin_selection=pin_selection) if panel else synthetic_inputs(root)
    family = root / "synthetic.fam"
    ordered = [f"family{index:04d}\tsample{index:04d}" for index in range(demo.SAMPLE_COUNT)]
    family.write_text("".join(f"{pair}\t0\t0\t0\t-9\n" for pair in ordered))
    loco = root / "qt.fit_1.loco"
    loco.write_bytes((root / "synthetic.loco").read_bytes())
    predictions = root / "qt.fit_pred.list"
    predictions.write_text(f"quantitative {loco}\n")
    document = json.loads(path.read_text())
    document.update(
        source_sha256={
            family.name: storage.file_digest(family).sha256,
            "synthetic.bed": "a" * 64,
            "synthetic.bim": "b" * 64,
        },
        sample_order_source=family.name,
        sample_order_sha256=hashlib.sha256("".join(f"{pair}\n" for pair in ordered).encode()).hexdigest(),
        step1_executable_sha256="b" * 64,
        sample_count=demo.SAMPLE_COUNT,
        qt_predictions=predictions.name,
        qt_loco_sha256=storage.file_digest(loco).sha256,
    )
    for name in ("qt_phenotypes", "qt_predictions", "covariates", "sample", "bgen"):
        document[f"{name}_sha256"] = storage.file_digest(root / document[name]).sha256
    shared_fields = {
        "source_sha256",
        "step1_executable_sha256",
        "bgen_sha256",
        "sample_sha256",
        "sample_order_source",
        "sample_order_sha256",
        "covariates_sha256",
        "covariate_columns",
        "sample_count",
        "chromosomes",
    }
    if panel:
        shared_fields.update(("variant_panel", "variant_panel_sha256", "expected_variant_count"))
    frozen = {name: value for name, value in document.items() if name in shared_fields or name.startswith("qt_")}
    receipt = root / "step1-commands.json"
    receipt.write_text(
        json.dumps(
            [
                {
                    "trait": "qt",
                    "return_code": 0,
                    "command": [
                        "regenie",
                        "--step",
                        "1",
                        "--qt",
                        "--bed",
                        "synthetic",
                        "--phenoFile",
                        "phenotypes.tsv",
                        "--phenoCol",
                        "quantitative",
                        "--covarFile",
                        "covariates.tsv",
                        "--covarColList",
                        "age",
                        "--out",
                        "qt.fit",
                    ],
                    "inputs": frozen,
                }
            ]
        )
    )
    document["step1_receipt_sha256"] = storage.file_digest(receipt).sha256
    path.write_text(json.dumps(document))
    return path


@pytest.mark.parametrize("panel", [False, True])
@pytest.mark.parametrize(("phase", "bits", "reason"), [(0, 16, "probability width"), (1, 8, "unphased")])
def test_strict_rejects_incompatible_final_encoding_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: int, bits: int, reason: str, *, panel: bool
) -> None:
    original = demo.encode_variant

    def change_record(index: int) -> bytes:
        if index != demo.VARIANT_COUNT - 2:
            return original(index)
        # The last even site survives panel selection. Keep its key and encode valid hard calls.
        identifier = f"synthetic_{index:04d}"
        metadata = b"".join(demo.encode_short_text(value) for value in (identifier, identifier, "22"))
        metadata += struct.pack("<IH", 100_000 + index, 2) + b"\x01\0\0\0A\x01\0\0\0G"
        payload = struct.pack("<IHBB", demo.SAMPLE_COUNT, 2, 2, 2) + bytes([2] * demo.SAMPLE_COUNT)
        payload += bytes([phase, bits]) + bytes(2 * demo.SAMPLE_COUNT * bits // 8)
        compressed = zlib.compress(payload)
        return metadata + struct.pack("<II", len(compressed) + 4, len(payload)) + compressed

    monkeypatch.setattr(demo, "encode_variant", change_record)
    path = strict_inputs(tmp_path / "fixture", panel=panel, pin_selection=panel)
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "run_cell", lambda cell: pytest.fail("Preflight must block every process"))
    arguments = ["matrix", "--inputs", str(path), "--modes", "qt"]
    output = tmp_path / "strict"
    monkeypatch.setattr(sys, "argv", [*arguments, "--out", str(output), "--strict"])
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    assert reason in report["evidence_error"]
    assert all(cell["status"] == "not_run" for cell in report["cells"])
    monkeypatch.setattr(sys, "argv", [*arguments, "--out", str(tmp_path / "exploration"), "--plan-only"])
    assert paper_matrix.main() == 0


@pytest.mark.parametrize("permuted", [False, True])
def test_strict_preflight_checks_embedded_order_against_matching_fam_and_sample(
    tmp_path: Path, *, permuted: bool
) -> None:
    path = strict_inputs(tmp_path / "fixture")
    document = json.loads(path.read_text())
    source = path.parent / document["bgen"]
    identifiers = [f"sample{index:04d}" for index in range(demo.SAMPLE_COUNT)]
    if permuted:
        identifiers[:2] = reversed(identifiers[:2])
    encoded = b"".join(demo.encode_short_text(identifier) for identifier in identifiers)
    block = struct.pack("<II", len(encoded) + 8, demo.SAMPLE_COUNT) + encoded
    header = struct.pack("<IIII4sI", 20 + len(block), 20, demo.VARIANT_COUNT, demo.SAMPLE_COUNT, b"bgen", (1 << 31) | 9)
    source.write_bytes(header + block + source.read_bytes()[24:])
    document["bgen_sha256"] = storage.file_digest(source).sha256
    receipt = path.parent / "step1-commands.json"
    history = json.loads(receipt.read_text())
    history[0]["inputs"]["bgen_sha256"] = document["bgen_sha256"]
    receipt.write_text(json.dumps(history))
    document["step1_receipt_sha256"] = storage.file_digest(receipt).sha256
    spec = paper_matrix.read_spec(document, path.parent, regenie_step2.AssociationMode.QUANTITATIVE, tmp_path)

    def validate() -> None:
        paper_matrix.validate_inputs(
            spec,
            document=document,
            directory=path.parent,
            binary=False,
            expected=demo.VARIANT_COUNT,
            chromosomes={"22"},
            digests={},
            strict=True,
        )

    if permuted:
        with pytest.raises(ValueError, match="Embedded BGEN IDs"):
            validate()
    else:
        validate()


@pytest.mark.parametrize(
    ("field", "declared", "recorded"),
    [
        ("sample_count", 128, 128.0),
        ("chromosomes", [22], [22.0]),
        ("chromosomes", [1], [True]),
        ("case_count", None, None),
    ],
)
def test_step1_receipt_rejects_changed_json_types_and_missing_keys(
    tmp_path: Path, field: str, declared: manifest.JsonValue, recorded: manifest.JsonValue
) -> None:
    path = strict_inputs(tmp_path / "fixture")
    document = json.loads(path.read_text())
    if declared is not None:
        document[field] = declared
    receipt = path.parent / "step1-commands.json"
    entries = json.loads(receipt.read_text())
    entries[0]["inputs"][field] = recorded
    receipt.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Step 1 receipt does not match"):
        paper_matrix.verify_step1_receipt(receipt, document, "qt", strict=True)


@pytest.mark.parametrize("panel", [False, True])
def test_step1_receipt_ignores_object_key_order_and_unrecorded_fields(tmp_path: Path, *, panel: bool) -> None:
    path = strict_inputs(tmp_path / "fixture", panel=panel)
    document = json.loads(path.read_text())
    document["source_sha256"] = dict(reversed(document["source_sha256"].items()))
    document["analysis_note"] = "Recorded after Step 1"
    paper_matrix.verify_step1_receipt(path.parent / "step1-commands.json", document, "qt", strict=True)


@pytest.mark.parametrize("strict", [False, True])
def test_panel_added_after_step1_blocks_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, strict: bool
) -> None:
    path = strict_inputs(tmp_path / "fixture", panel=True)
    document = json.loads(path.read_text())
    receipt = path.parent / "step1-commands.json"
    entries = json.loads(receipt.read_text())
    for field in ("variant_panel", "variant_panel_sha256", "expected_variant_count"):
        del entries[0]["inputs"][field]
    receipt.write_text(json.dumps(entries))
    document["step1_receipt_sha256"] = storage.file_digest(receipt).sha256
    path.write_text(json.dumps(document))
    output = tmp_path / "results"
    arguments = ["matrix", "--inputs", str(path), "--out", str(output), "--modes", "qt"]
    if strict:
        arguments.append("--strict")
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "run_cell", lambda cell: pytest.fail("Panel was not frozen at Step 1"))
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    assert "Step 1 variant_panel" in report["evidence_error"]
    assert all(cell["status"] == "not_run" for cell in report["cells"])


@pytest.mark.parametrize("change_manifest", [False, True])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("variant_panel", None),
        ("variant_panel_sha256", None),
        ("expected_variant_count", None),
        ("variant_panel", "other/panel.json"),
        ("variant_panel_sha256", "a" * 64),
        ("expected_variant_count", 15),
        ("expected_variant_count", 16.0),
        ("expected_variant_count", True),
    ],
)
def test_step1_panel_fields_match_in_both_directions(
    tmp_path: Path, field: str, value: manifest.JsonValue, *, change_manifest: bool
) -> None:
    path = strict_inputs(tmp_path / "fixture", panel=True)
    document = json.loads(path.read_text())
    receipt = path.parent / "step1-commands.json"
    entries = json.loads(receipt.read_text())
    frozen = entries[0]["inputs"]
    if value is True:
        # Numeric equality alone accepts true in place of an integer one.
        document[field] = frozen[field] = 1
    changed = document if change_manifest else frozen
    if value is None:
        del changed[field]
    else:
        changed[field] = value
    receipt.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Step 1"):
        paper_matrix.verify_step1_receipt(receipt, document, "qt", strict=True)


def test_step1_null_panel_fields_do_not_match_an_absent_panel(tmp_path: Path) -> None:
    path = strict_inputs(tmp_path / "fixture", panel=True)
    document = json.loads(path.read_text())
    receipt = path.parent / "step1-commands.json"
    entries = json.loads(receipt.read_text())
    for field in ("variant_panel", "variant_panel_sha256"):
        del document[field]
        entries[0]["inputs"][field] = None
    receipt.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Step 1 variant_panel"):
        paper_matrix.verify_step1_receipt(receipt, document, "qt", strict=True)


def write_panel_reference(cell: paper_matrix.Cell, root: Path, *, mismatch: bool = False) -> None:
    """Simulate REGENIE output with a configurable single-allele error at fixed row count."""
    trait = "quantitative" if cell.mode == regenie_step2.AssociationMode.QUANTITATIVE else "binary"
    keys = (root / "panel/panel.keys.tsv").read_text().splitlines()
    if mismatch:
        keys[1] = keys[1].removesuffix("G") + "T"
    table = Path(f"{cell.output_root}_{trait}.regenie")
    table.write_text(keys[0] + "\tN\tBETA\tA1FREQ\n" + "".join(f"{key}\t128\t0\t0.5\n" for key in keys[1:]))
    cell.output_root.with_suffix(".log").touch()


@pytest.mark.parametrize("scratch_name", [None, "private scratch"])
@pytest.mark.parametrize("bad_mode", list(regenie_step2.AssociationMode))
def test_variant_panel_checks_each_reference_key_before_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_mode: regenie_step2.AssociationMode, scratch_name: str | None
) -> None:
    path = panel_inputs(tmp_path / "fixture")
    output = tmp_path / "results"
    arguments = ["matrix", "--inputs", str(path), "--out", str(output)]
    scratch = None
    if scratch_name is not None:
        scratch = tmp_path / scratch_name
        scratch.mkdir(mode=0o700)
        arguments.extend(["--parity-scratch", str(scratch)])
    inspect_output = paper_matrix.inspect_output
    connect = sqlite3.connect
    directories: list[Path] = []

    def open_index(database: Path) -> sqlite3.Connection:
        directories.append(database.parent)
        return connect(database)

    def run(cell: paper_matrix.Cell) -> None:
        if cell.implementation == paper_matrix.Implementation.UPSTREAM:
            write_panel_reference(cell, path.parent, mismatch=cell.mode == bad_mode)
        cell.status = paper_matrix.Status.PASSED
        cell.return_code = 0

    def inspect(cell: paper_matrix.Cell, trait: str, expected: int) -> None:
        if cell.implementation == paper_matrix.Implementation.UPSTREAM:
            inspect_output(cell, trait, expected)

    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(sqlite3, "connect", open_index)
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "run_cell", run)
    monkeypatch.setattr(paper_matrix, "inspect_output", inspect)
    monkeypatch.setattr(
        paper_matrix, "compare", lambda *args, **kwargs: pytest.fail("Unverified panel reached comparison")
    )
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    failed = [cell for cell in report["cells"] if cell["status"] == "failed"]
    assert len(failed) == 1
    assert failed[0]["mode"] == bad_mode and failed[0]["implementation"] == "regenie_cpu"
    assert failed[0]["variant_rows"] == demo.VARIANT_COUNT // 2
    assert "Unverified variant panel" in report["evidence_error"]
    assert [directory.parent for directory in directories] == [
        scratch or output / mode / paper_matrix.Implementation.UPSTREAM for mode in regenie_step2.AssociationMode
    ]
    assert all(not directory.exists() for directory in directories)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "changed_file", [None, "panel.json", "panel.keys.tsv", "selection.json", "panel.bgen.bgi", "storage_failure"]
)
def test_variant_panel_rechecked_before_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed_file: str | None, *, strict: bool
) -> None:
    path = strict_inputs(tmp_path / "fixture", panel=True, pin_selection=changed_file == "selection.json")
    output = tmp_path / "results"
    arguments = ["matrix", "--inputs", str(path), "--out", str(output), "--modes", "qt"]
    if strict:
        arguments.append("--strict")
    provenance = {
        "g": {"executable_sha256": "a" * 64, "native_extension_sha256": "b" * 64},
        "regenie": {"executable_sha256": "c" * 64},
    }

    def run(cell: paper_matrix.Cell) -> None:
        if cell.implementation == paper_matrix.Implementation.UPSTREAM:
            write_panel_reference(cell, path.parent)
        if cell.implementation == paper_matrix.Implementation.GPU and changed_file not in (None, "storage_failure"):
            (path.parent / "panel" / changed_file).write_text("changed")
        cell.status = paper_matrix.Status.PASSED
        cell.return_code = 0

    def compare(**options: object) -> dict[str, str]:
        assert changed_file is None and options["strict"] is strict
        return {"status": "passed"}

    def fail_storage(database: Path) -> sqlite3.Connection:
        raise sqlite3.OperationalError("storage_failure")

    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: provenance)
    monkeypatch.setattr(paper_matrix, "run_cell", run)
    monkeypatch.setattr(paper_matrix, "inspect_output", lambda *args: None)
    monkeypatch.setattr(paper_matrix, "verify_native_output", lambda *args: None)
    monkeypatch.setattr("tooling.benchmark.paper_parity.compare_outputs", compare)
    if changed_file == "storage_failure":
        monkeypatch.setattr(sqlite3, "connect", fail_storage)
    assert paper_matrix.main() == (0 if changed_file is None else 1)
    report = json.loads((output / "report.json").read_text())
    if changed_file is None:
        assert report["status"] == "passed"
    elif changed_file == "storage_failure":
        assert report["cells"][0]["status"] == "failed"
        assert changed_file in report["cells"][0]["reason"]
    else:
        assert all(cell["status"] == "passed" for cell in report["cells"])
        assert changed_file in report["evidence_error"]
        if changed_file == "selection.json":
            original = storage.file_digest(path.parent / "selection/selection.json").sha256
            assert report["input_sha256"][str(path.parent / "panel/selection.json")] == original


@pytest.mark.parametrize(
    ("alteration", "reason"),
    [
        ("sample", "Oxford sample order"),
        ("family", "FAM digest"),
        ("loco", "qt_loco_sha256 mismatch"),
        ("receipt", "step1_receipt_sha256"),
        ("order_hash", "Ordered FID/IID digest"),
        ("bgen_hash", "bgen_sha256"),
        ("command", "Missing Step 1 command"),
    ],
)
def test_strict_inputs_block_all_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alteration: str, reason: str
) -> None:
    root = tmp_path / "fixture"
    path = strict_inputs(root)
    document = json.loads(path.read_text())
    if alteration == "sample":
        sample = root / "synthetic.sample"
        rows = sample.read_text().splitlines()
        rows[2], rows[3] = rows[3], rows[2]
        sample.write_text("\n".join(rows) + "\n")
        document["sample_sha256"] = storage.file_digest(sample).sha256
    elif alteration == "family":
        family = root / "synthetic.fam"
        family.write_text(family.read_text().replace("family0000", "newfamily"))
    elif alteration == "loco":
        predictions = root / "qt.fit_1.loco"
        predictions.write_text(predictions.read_text().replace("22 0 ", "22 1 "))
    elif alteration == "receipt":
        del document["step1_receipt_sha256"]
    elif alteration == "order_hash":
        document["sample_order_sha256"] = "d" * 64
    elif alteration == "bgen_hash":
        del document["bgen_sha256"]
    else:
        receipt = root / "step1-commands.json"
        receipt.write_text(receipt.read_text().replace('"--step", "1"', '"--step", "2"'))
        document["step1_receipt_sha256"] = storage.file_digest(receipt).sha256
    path.write_text(json.dumps(document))
    output = tmp_path / "results"
    monkeypatch.setattr(
        sys, "argv", ["matrix", "--strict", "--inputs", str(path), "--out", str(output), "--modes", "qt"]
    )
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "run_cell", lambda cell: pytest.fail("Preflight must block every process"))
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    assert report["strict"] and report["status"] == "failed"
    assert reason in report["evidence_error"]
    assert all(cell["status"] == "not_run" for cell in report["cells"])


@pytest.mark.parametrize(
    ("original", "replacement", "reason"),
    [
        ("--qt", ["--qt", "--bt"], "trait coding"),
        ("--qt", ["--qt", "--cc12"], "trait coding"),
        ("--qt", ["--qt", "--step=2"], "Step 1 command"),
        ("quantitative", ["binary"], "column selection"),
        ("quantitative", ["quantitative", "--phenoColList=quantitative"], "column selection"),
        ("age", ["age,sex"], "column selection"),
        ("age", [], "Missing Step 1 value"),
        ("phenotypes.tsv", ["other.tsv"], "--phenoFile"),
        ("covariates.tsv", ["other.tsv"], "--covarFile"),
        ("synthetic", ["another_panel"], "BED panel"),
        ("--bed", ["--pgen"], "PGEN panel"),
        ("--bed", ["--bgen"], "BGEN panel"),
        ("synthetic", ["synthetic", "--pgen", "panel"], "one training panel"),
        ("--out", [], "--out"),
        ("qt.fit", [], "Missing Step 1 value"),
        ("qt.fit", ["qt.fit", "--out=qt.fit"], "--out"),
        ("qt.fit", ["other/qt.fit"], "--out"),
        ("qt.fit", ["other/"], "--out"),
    ],
)
def test_strict_receipt_rejects_inconsistent_command_even_with_updated_digest(
    tmp_path: Path, original: str, replacement: list[str], reason: str
) -> None:
    path = strict_inputs(tmp_path / "fixture")
    document = json.loads(path.read_text())
    receipt = path.parent / "step1-commands.json"
    entries = json.loads(receipt.read_text())
    command = entries[0]["command"]
    index = command.index(original)
    command[index : index + 1] = replacement
    receipt.write_text(json.dumps(entries))
    document["step1_receipt_sha256"] = storage.file_digest(receipt).sha256
    spec = paper_matrix.read_spec(document, path.parent, regenie_step2.AssociationMode.QUANTITATIVE, tmp_path)
    with pytest.raises(ValueError, match=reason):
        paper_matrix.validate_inputs(
            spec,
            document=document,
            directory=path.parent,
            binary=False,
            expected=32,
            chromosomes={"22"},
            digests={},
            strict=True,
        )


def test_step1_binary_command_requires_cc12_and_accepts_singleton_column_lists(tmp_path: Path) -> None:
    path = strict_inputs(tmp_path / "fixture")
    document = json.loads(path.read_text())
    for suffix in ("pgen", "pvar", "psam"):
        manifest.mapping(document["source_sha256"], "source_sha256")[f"panel.{suffix}"] = "b" * 64
    command: list[manifest.JsonValue] = [
        "regenie",
        "--step=1",
        "--bt",
        "--pgen",
        "panel",
        "--phenoFile",
        str(path.parent / "phenotypes.tsv"),
        "--phenoColList=binary",
        "--out=bt",
        "--covarFile=covariates.tsv",
        "--covarCol",
        "age",
    ]
    with pytest.raises(ValueError, match="trait coding"):
        paper_matrix.verify_step1_command(command, document, "bt", path.parent)
    paper_matrix.verify_step1_command([*command, "--cc12"], document, "bt", path.parent)


@pytest.mark.parametrize(
    ("arguments", "names"),
    [
        (["--bed", "training"], {"training.bed", "training.bim", "training.fam"}),
        (["--pgen=dir/train.v1"], {"train.v1.pgen", "train.v1.pvar.gz", "train.v1.psam.gz"}),
        (
            ["--bgen", "training.bgen", "--sample=training.sample", "--bgi", "index.bgi"],
            {"training.bgen", "training.sample", "index.bgi"},
        ),
        (["--bgen", "embedded.bgen"], {"embedded.bgen"}),
    ],
)
def test_step1_requires_each_training_component_and_filter(arguments: list[str], names: set[str]) -> None:
    command = [*arguments, "--keep=first,second", "--remove", "third", "--extract", "fourth,fifth", "--exclude=sixth"]
    expected = names | {"first", "second", "third", "fourth", "fifth", "sixth"}
    sources: dict[str, manifest.JsonValue] = dict.fromkeys(expected, "a" * 64)
    assert paper_matrix.step1_training_sources(command, sources) == expected
    for missing in expected:
        with pytest.raises(ValueError, match="source hash"):
            paper_matrix.step1_training_sources(command, {name: sources[name] for name in expected - {missing}})


@pytest.mark.parametrize(
    "options",
    [
        ["--keep=ids,,other"],
        ["--keep=a/ids,b/ids"],
        ["--extract", "ids", "--extract=other"],
        ["--sample=ids", "--sample=other"],
    ],
)
def test_step1_rejects_ambiguous_file_lists(options: list[str]) -> None:
    sources: dict[str, manifest.JsonValue] = dict.fromkeys(("file.bgen", "ids", "other"), "a" * 64)
    with pytest.raises(ValueError):
        paper_matrix.step1_training_sources(["--bgen=file.bgen", *options], sources)


@pytest.mark.parametrize(
    "components",
    [
        ["panel.pgen", "panel.pvar.zst", "panel.psam"],
        ["panel.pgen.gz", "panel.pvar", "panel.psam"],
    ],
)
def test_step1_rejects_unsupported_pgen_compression(components: list[str]) -> None:
    sources: dict[str, manifest.JsonValue] = dict.fromkeys(components, "a" * 64)
    with pytest.raises(ValueError, match="PGEN panel"):
        paper_matrix.step1_training_sources(["--pgen=panel"], sources)


def mapped_step1_inputs(root: Path) -> Path:
    """Keep historical paths in the receipt while providing local copies only in inputs.json."""
    path = strict_inputs(root)
    document = json.loads(path.read_text())
    receipt = root / "step1-commands.json"
    entries = json.loads(receipt.read_text())
    command = entries[0]["command"]
    start = command.index("--bed")
    command[start : start + 2] = ["--pgen=/historical/train", "--keep", "cohort.keep", "--extract=markers"]
    local = root / "archive"
    local.mkdir()
    files: dict[str, str] = {}
    for name in ("train.pgen", "train.pvar", "train.psam", "cohort.keep", "markers"):
        copy = local / f"copy-{name}"
        copy.write_text(name)
        files[name] = str(copy.relative_to(root))
        document["source_sha256"][name] = storage.file_digest(copy).sha256
    entries[0]["inputs"]["source_sha256"] = document["source_sha256"]
    receipt.write_text(json.dumps(entries))
    document["step1_receipt_sha256"] = storage.file_digest(receipt).sha256
    document["step1_source_files"] = files
    path.write_text(json.dumps(document))
    return path


@pytest.mark.parametrize(
    "alteration", ["missing_key", "missing_file", "wrong_hash", "absolute", "parent", "symlink", "unknown"]
)
def test_strict_mapped_sources_block_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alteration: str
) -> None:
    path = mapped_step1_inputs(tmp_path / "fixture")
    document = json.loads(path.read_text())
    files = document["step1_source_files"]
    name = "train.psam"
    copy = path.parent / files[name]
    if alteration == "missing_key":
        del files[name]
    elif alteration == "missing_file":
        copy.unlink()
    elif alteration == "wrong_hash":
        copy.write_text("not the original sample table")
    elif alteration == "absolute":
        files[name] = str(copy)
    elif alteration == "parent":
        files[name] = f"../fixture/{files[name]}"
    elif alteration == "symlink":
        target = copy.rename(tmp_path / name)
        copy.symlink_to(target)
    else:
        files["unrecorded"] = files[name]
    path.write_text(json.dumps(document))
    output = tmp_path / "results"
    monkeypatch.setattr(
        sys, "argv", ["matrix", "--strict", "--inputs", str(path), "--out", str(output), "--modes", "qt"]
    )
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "run_cell", lambda cell: pytest.fail("Preflight must block every process"))
    assert paper_matrix.main() == 1
    report = json.loads((output / "report.json").read_text())
    assert report["evidence_error"]
    assert all(cell["status"] == "not_run" for cell in report["cells"])


@pytest.mark.parametrize("options", [["--modes", "bt_firth"], ["--plan-only"], ["--skip-gpu"]])
def test_strict_rejects_partial_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str]) -> None:
    arguments = ["matrix", "--strict", "--inputs", str(tmp_path / "inputs"), "--out", str(tmp_path / "results")]
    monkeypatch.setattr(sys, "argv", [*arguments, *options])
    with pytest.raises(SystemExit) as error:
        paper_matrix.main()
    assert error.value.code == 2


@pytest.mark.parametrize("case", ["rehash", "malformed", "without_strict", "repeated"])
def test_independent_manifest_pin_fails_before_probing_executables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    path = strict_inputs(tmp_path / "fixture")
    digest = storage.file_digest(path).sha256
    output = tmp_path / "results"
    if case == "rehash":
        # A complete replacement may pass every internal digest comparison.
        path.write_bytes(path.read_bytes() + b"\n")
    if case == "malformed":
        digest = "Z" * 64
    arguments = ["matrix", "--inputs", str(path), "--out", str(output), "--inputs-sha256", digest]
    if case != "without_strict":
        arguments.append("--strict")
    if case == "repeated":
        arguments[arguments.index(digest)] = "0" * 64
        arguments.append(f"--inputs-sha256={digest}")
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: pytest.fail("Unexpected executable probe"))
    with pytest.raises(SystemExit) as error:
        paper_matrix.main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert ("--inputs-sha256 mismatch" if case == "rehash" else "--inputs-sha256 requires") in message
    assert not output.exists()


@pytest.mark.parametrize(
    "scenario",
    [
        "ok",
        "mapped",
        "source_changed",
        "missing_gpu",
        "input_changed",
        "missing_binary_hash",
        "comparison_skipped",
        "scratch_error",
    ],
)
def test_strict_comparison_requires_complete_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    mapped = scenario in ("mapped", "source_changed")
    path = mapped_step1_inputs(tmp_path / "fixture") if mapped else strict_inputs(tmp_path / "fixture")
    output = tmp_path / "results"
    arguments = ["matrix", "--strict", "--inputs", str(path), "--out", str(output), "--modes", "qt"]
    digest = storage.file_digest(path).sha256
    if mapped:
        arguments.extend(["--inputs-sha256", digest])
    if scenario == "scratch_error":
        arguments.extend(["--parity-scratch", str(tmp_path)])
    monkeypatch.setattr(sys, "argv", arguments)
    provenance = {
        "g": {"executable_sha256": "a" * 64, "native_extension_sha256": "b" * 64},
        "regenie": {"executable_sha256": None if scenario == "missing_binary_hash" else "c" * 64},
    }
    comparisons: list[object] = []

    def run(cell: paper_matrix.Cell) -> None:
        if cell.implementation == paper_matrix.Implementation.GPU:
            if scenario == "missing_gpu":
                return
            if scenario == "input_changed":
                (path.parent / "qt.fit_1.loco").write_text("changed")
            if scenario == "source_changed":
                (path.parent / "archive/copy-markers").write_text("changed")
        cell.status = paper_matrix.Status.PASSED
        cell.return_code = 0

    def record(**arguments: object) -> dict[str, str]:
        comparisons.append(arguments["strict"])
        if scenario == "scratch_error":
            assert arguments["parity_scratch"] == tmp_path
            raise ValueError("Scratch space exhausted")
        return {"status": "not_run" if scenario == "comparison_skipped" else "passed"}

    monkeypatch.setattr(paper_matrix, "environment", lambda *args: provenance)
    monkeypatch.setattr(paper_matrix, "run_cell", run)
    monkeypatch.setattr(paper_matrix, "inspect_output", lambda *args: None)
    monkeypatch.setattr(paper_matrix, "verify_native_output", lambda *args: None)
    monkeypatch.setattr("tooling.benchmark.paper_parity.compare_outputs", record)
    success = scenario in ("ok", "mapped")
    assert paper_matrix.main() == (0 if success else 1)
    assert comparisons == ([True, True] if success or scenario in ("comparison_skipped", "scratch_error") else [])
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == ("passed" if success else "failed")
    if mapped:
        assert report["expected_inputs_sha256"] == report["input_sha256"][str(path)] == digest
        document = json.loads(path.read_text())
        for name, location in document["step1_source_files"].items():
            assert report["input_sha256"][str(path.parent / location)] == document["source_sha256"][name]
    if scenario == "source_changed":
        assert "Input changed after preflight" in report["evidence_error"]
    if scenario == "scratch_error":
        assert "Scratch space exhausted" in (output / "report.md").read_text()


def write_native_result(root: Path, directory: Path, device: str, alteration: str) -> None:
    """Create an internally consistent native QT result, including plan and part digests."""
    run = root / "quantitative.run"
    (run / "parts").mkdir(parents=True)
    bgen = directory / "synthetic.bgen"
    metadata = bgen.stat()
    sample = directory / "synthetic.sample"
    identifiers = preflight.read_sample_identifiers(sample, demo.SAMPLE_COUNT)
    indices = list(range(demo.SAMPLE_COUNT))
    if alteration == "order":
        indices[:2] = reversed(indices[:2])

    def identity(path: Path) -> dict[str, object]:
        digest = storage.file_digest(path)
        return {"content_hash_algorithm": "sha256", "content_sha256": digest.sha256, "size": digest.size_bytes}

    plan = {
        "association_mode": "regenie2_binary" if alteration == "model" else "regenie2_linear",
        "binary_correction_plan": {"method": "score_only", "firth_se": alteration == "firth_se"},
        "output_writer": {
            "parquet_part_binding": "execution_plan_hash_sha256_v2",
            "result_statistic_dtypes": {"BETA": "float32", "SE": "float32", "CHISQ": "float64", "LOG10P": "float64"},
        },
        "jax_policy": {"device": "cpu" if alteration in ("cpu", "policy") else device},
        "variant_count": demo.VARIANT_COUNT,
        "sample_count": demo.SAMPLE_COUNT,
        "sample_set_fingerprint": preflight.fingerprint_sample_set(identifiers, indices),
        "phenotype_name": "binary" if alteration == "trait" else "quantitative",
        "covariate_names": ["intercept", "sex" if alteration == "columns" else "age"],
        "bgen": {
            "content_hash_algorithm": "opened-file-identity",
            "configured_path": str(bgen),
            "path": str(bgen),
            "size": metadata.st_size,
            "device": metadata.st_dev,
            "inode": metadata.st_ino + int(alteration == "bgen"),
            "mtime_ns": metadata.st_mtime_ns,
            "ctime_ns": metadata.st_ctime_ns,
        },
        "sample": identity(sample),
        "phenotype_file": identity(directory / "phenotypes.tsv"),
        "covariate_file": identity(directory / "covariates.tsv"),
        "prediction_inputs": {
            "prediction_list": identity(directory / ("binary.list" if alteration == "list" else "qt.fit_pred.list")),
            "loco_files": [
                {
                    "phenotype": "quantitative",
                    **identity(sample if alteration == "loco" else directory / "qt.fit_1.loco"),
                }
            ],
        },
    }
    digest = hashlib.sha256(outputs.compact_plan_json(plan).encode()).hexdigest()
    part = run / "parts/part.parquet"
    commits = [
        {
            "chunk_identifier": 0,
            "variant_start_index": 0,
            "variant_stop_index": demo.VARIANT_COUNT,
            "row_count": demo.VARIANT_COUNT,
            "chunk_file_name": part.name,
        }
    ]
    row = ["22", 1, "marker", "A", "G", 0.5, 1.0, demo.SAMPLE_COUNT, 0.0, 1.0, 0.0, 0.0, "score", "success"]
    table = pa.table([[value] * demo.VARIANT_COUNT for value in row], schema=association_rows.STEP2_SCHEMA)
    pyarrow.parquet.write_table(
        table.replace_schema_metadata(
            {
                b"g.output.execution_plan_hash": digest.encode(),
                b"g.output.chunk_commits": json.dumps(commits).encode(),
            }
        ),
        part,
    )
    if alteration != "missing":
        (run / "run_manifest.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "runtime": {"device": "cpu" if alteration in ("cpu", "runtime") else device},
                    "execution_plan": plan,
                    "execution_plan_hash": digest,
                    "committed_chunks": commits,
                    "part_sha256": {part.name: storage.file_digest(part).sha256},
                }
            )
        )


@pytest.mark.parametrize(
    ("alteration", "reason"),
    [
        ("ok", ""),
        ("missing", "manifest count"),
        ("cpu", "device"),
        ("runtime", "device"),
        ("policy", "device"),
        ("trait", "phenotype"),
        ("model", "association"),
        ("firth_se", "firth_se"),
        ("order", "sample selection"),
        ("columns", "covariate_names"),
        ("list", "prediction_list"),
        ("loco", "LOCO file"),
        ("bgen", "BGEN identity"),
    ],
)
def test_strict_matrix_binds_complete_native_results_before_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alteration: str, reason: str
) -> None:
    path = strict_inputs(tmp_path / "fixture")
    output = tmp_path / "results"
    provenance = {
        "g": {"executable_sha256": "a" * 64, "native_extension_sha256": "b" * 64},
        "regenie": {"executable_sha256": "c" * 64},
    }

    def run(cell: paper_matrix.Cell) -> None:
        if cell.implementation == paper_matrix.Implementation.UPSTREAM:
            Path(f"{cell.output_root}_quantitative.regenie").write_text(
                "ID CHROM N BETA A1FREQ\n" + "a 22 128 0 0.5\n" * demo.VARIANT_COUNT
            )
            cell.output_root.with_suffix(".log").write_text("finished")
        elif cell.implementation == paper_matrix.Implementation.CPU:
            write_native_result(cell.output_root, path.parent, "cpu", "ok")
        else:
            write_native_result(cell.output_root, path.parent, "gpu", alteration)
        cell.status = paper_matrix.Status.PASSED
        cell.return_code = 0

    def compare(**options: object) -> dict[str, str]:
        assert not reason and options["strict"]
        return {"status": "passed"}

    monkeypatch.setattr(
        sys, "argv", ["matrix", "--inputs", str(path), "--out", str(output), "--modes", "qt", "--strict"]
    )
    monkeypatch.setattr(paper_matrix, "environment", lambda *args: provenance)
    monkeypatch.setattr(paper_matrix, "run_cell", run)
    monkeypatch.setattr("tooling.benchmark.paper_parity.compare_outputs", compare)
    assert paper_matrix.main() == int(bool(reason))
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == ("failed" if reason else "passed")
    assert report["cells"][1]["native_evidence"]["device"] == "cpu"
    gpu = report["cells"][2]
    assert gpu["variant_rows"] == demo.VARIANT_COUNT
    if reason:
        assert gpu["status"] == "failed" and reason in report["evidence_error"]
        assert all(cell["comparison"]["status"] == "not_run" for cell in report["cells"])
    else:
        assert gpu["native_evidence"]["device"] == "gpu"
        assert (
            gpu["native_evidence"]["sample_set_fingerprint"]
            == report["cells"][1]["native_evidence"]["sample_set_fingerprint"]
        )


def test_strict_firth_matches_native_score_from_same_implementation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Supply distinct native score directories even when Firth was requested first."""
    path = strict_inputs(tmp_path / "fixture")
    document = json.loads(path.read_text())
    for label in ("bt_predictions", "bt_phenotypes"):
        document[f"{label}_sha256"] = storage.file_digest(path.parent / document[label]).sha256
    document["bt_loco_sha256"] = storage.file_digest(path.parent / "synthetic.loco").sha256
    path.write_text(json.dumps(document))
    output = tmp_path / "results"
    arguments = ["matrix", "--strict", "--inputs", str(path), "--out", str(output), "--modes", "bt_firth", "bt_score"]
    monkeypatch.setattr(sys, "argv", arguments)
    pairs: dict[Path, Path | None] = {}

    def run(cell: paper_matrix.Cell) -> None:
        cell.status = paper_matrix.Status.PASSED
        cell.return_code = 0

    def record(*, native_output_root: Path, native_score_root: Path | None, **options: object) -> dict[str, object]:
        pairs[native_output_root] = native_score_root
        assert options["strict"] and options["firth_p_threshold"] == 0.05
        return {"status": "passed", "issues": []}

    monkeypatch.setattr(paper_matrix, "environment", lambda *args: {})
    monkeypatch.setattr(paper_matrix, "verify_step1_receipt", lambda *args, **kwargs: None)
    monkeypatch.setattr(paper_matrix, "run_cell", run)
    monkeypatch.setattr(paper_matrix, "inspect_output", lambda *args: None)
    monkeypatch.setattr(paper_matrix, "verify_execution_evidence", lambda *args: None)
    monkeypatch.setattr(paper_matrix, "verify_native_output", lambda *args: None)
    monkeypatch.setattr("tooling.benchmark.paper_parity.compare_outputs", record)
    assert paper_matrix.main() == 0
    assert pairs == {
        output / "bt_score/g_cpu/association": None,
        output / "bt_score/g_gpu/association": None,
        output / "bt_firth/g_cpu/association": output / "bt_score/g_cpu/association",
        output / "bt_firth/g_gpu/association": output / "bt_score/g_gpu/association",
    }
    mode = regenie_step2.AssociationMode.BINARY_FIRTH
    reference = paper_matrix.Cell(mode, paper_matrix.Implementation.UPSTREAM, [], output / "reference")
    native = paper_matrix.Cell(mode, paper_matrix.Implementation.CPU, [], output / "native")
    run(reference)
    run(native)
    paper_matrix.compare(native, reference, "binary", strict=True, upstream_score_table=output / "scores")
    assert native.comparison["status"] == "failed"
    assert "native score-only" in str(native.comparison["issues"])
