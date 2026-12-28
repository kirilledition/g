"""Check native INFO selection end to end with equal dosages and distinct posteriors."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tests import test_qt_precision as fixture
from tooling.workbench import outputs

# Each block of four observed participants has dosages [0, 1, 1, 2].
# At dosage one, the two homozygotes each have posterior probability weight / 255.
# The posterior INFO on complete blocks is therefore 1 - 2 * mean(weight) / 255.
TARGET_WEIGHTS = (85, 85, 17, 17, 30, 30, 17, 17, 17)
EXTRA_WEIGHTS = (85, 85, 102, 102, 0, 0, 17, 17, 17)
LOW = 0.866666666
HIGH = 0.866666667


def write_inputs(directory: Path) -> None:
    """Give the target only the first 12 participants and the companion all 16."""
    fixture.write_inputs(directory)
    table = directory / "phenotypes.tsv"
    header, *rows = table.read_text().splitlines()
    for index, line in enumerate(rows):
        fields = line.split("\t")
        if int(fields[1][1:]) >= 12:
            fields[2] = "NA"
            rows[index] = "\t".join(fields)
    table.write_text("\n".join([header, *rows, ""]))

    records = []
    for position, (target, extra) in enumerate(zip(TARGET_WEIGHTS, EXTRA_WEIGHTS, strict=True), start=1):
        bits = 16 if position in (2, 4, 6, 8) else 8
        reverse = position % 2 == 0
        probabilities = np.zeros((fixture.SAMPLE_COUNT, 2), dtype=np.int32)
        probabilities[3 if reverse else 0 :: 4, 0] = 255
        for block, weight in enumerate((target, target, target, extra)):
            probabilities[4 * block + 1 : 4 * block + 3] = [weight, 255 - 2 * weight]
        missing = np.zeros(fixture.SAMPLE_COUNT, dtype=np.bool_)
        if position in (7, 8):
            missing[:4] = True
            probabilities[missing] = 0
        probabilities *= ((1 << bits) - 1) // 255
        record = fixture.Variant(bits, probabilities, missing, reverse).encode(position)
        # Both BGEN identifiers are deliberately duplicated across two distinct variants.
        records.append(record.replace(b"v8", b"v7", 2) if position == 8 else record)
    (directory / "input.bgen").write_bytes(
        struct.pack("<IIII4sI", 20, 20, len(records), fixture.SAMPLE_COUNT, b"bgen", 9) + b"".join(records)
    )


def scan(
    directory: Path,
    name: str,
    *options: str,
    resume: bool = False,
    firth: bool = False,
    reject: bool = False,
) -> Path:
    """Exercise the native CLI in one CPU process to share compiled kernels."""
    import g._core

    config = directory / ("resume.toml" if resume else "run.toml")
    analysis = (
        ["--bt", "--phenoCol", "status", "--binary-fallback", "firth_approximate", "--pThresh", "0.99"]
        if firth
        else ["--qt", "--phenoCol", "target", "--phenoCol", "companion"]
    )
    result = g._core.cli.run(
        [
            "regenie",
            "--config",
            str(config),
            *analysis,
            "--bsize",
            str(fixture.BLOCK_WIDTH),
            "--bgen",
            str(directory / "input.bgen"),
            "--sample",
            str(directory / "input.sample"),
            "--phenoFile",
            str(directory / "phenotypes.tsv"),
            "--covarFile",
            str(directory / "covariates.tsv"),
            "--covarCol",
            "age",
            "--pred",
            str(directory / "predictions.list"),
            "--out",
            str(directory / name),
            *options,
        ]
    )
    message = "".join(result.stderr_chunks)
    if reject:
        assert result.exit_code != 0 and "info_filter" in message, message
    else:
        assert result.exit_code == 0, message
    return directory / f"{name}.g"


def read(output: Path, trait: str, expected: list[int]) -> pa.Table:
    """Require original chunk coverage even if the entire Parquet file has zero rows."""
    (run,) = output.glob(f"trait_*_{trait}.regenie2_*.run")
    manifest = json.loads((run / "run_manifest.json").read_bytes())
    assert manifest["status"] == "completed"
    commits = manifest["committed_chunks"]
    assert [row["variant_start_index"] for row in commits] == [0, 4, 8]
    assert [row["variant_stop_index"] for row in commits] == [4, 8, 9]
    assert [row["row_count"] for row in commits] == [
        sum(start < position <= start + 4 for position in expected) for start in (0, 4, 8)
    ]
    parts = sorted((run / "parts").glob("*.parquet"))
    execution_plan = manifest["execution_plan"]
    assert execution_plan["output_writer"]["parquet_part_binding"] == "execution_plan_hash_v1"
    expected_hash = manifest["execution_plan_hash"].encode("ascii")
    footer_records: list[dict[str, object]] = []
    for part in parts:
        metadata = pq.read_metadata(part).metadata
        assert metadata[b"g.output.execution_plan_hash"] == expected_hash
        if "info_filter" in execution_plan:
            assert metadata[b"g.output.info_filter_plan_hash"] == expected_hash
        else:
            assert b"g.output.info_filter_plan_hash" not in metadata
        footer_records.extend(json.loads(metadata[b"g.output.chunk_commits"]))
    assert footer_records == commits
    table = pa.concat_tables([pq.read_table(part) for part in parts])
    assert table.schema.field("INFO").type == pa.float32()
    assert table["GENPOS"].to_pylist() == expected
    return table


def compare(baseline: pa.Table, output: Path, trait: str, expected: list[int]) -> None:
    """Check physical rows and INFO independently of the application arithmetic."""
    table = read(output, trait, expected)
    selected = baseline.take(pa.array([position - 1 for position in expected], type=pa.int32()))
    assert table.drop(["INFO"]).equals(selected.drop(["INFO"]))
    for index, position in enumerate(expected):
        weight = TARGET_WEIGHTS[position - 1]
        if trait != "target":
            weight = (3 * weight + EXTRA_WEIGHTS[position - 1]) / 4
        assert table["INFO"][index].as_py() == np.float32(1 - 2 * weight / 255)
        expected_count = (12 if trait == "target" else 16) - (4 if position in (7, 8) else 0)
        assert table["N"][index].as_py() == expected_count


def verify(directory: Path) -> None:
    """Distinguish a union failure, a target-only failure and an unrounded cutoff."""
    original = scan(directory, "unfiltered")
    outputs.validate_completed_outputs(original, ("target", "companion"), len(TARGET_WEIGHTS))
    target = read(original, "target", list(range(1, 10)))
    companion = read(original, "companion", list(range(1, 10)))
    assert target["INFO"].to_pylist() == companion["INFO"].to_pylist() == [1.0] * 9
    assert target["ID"].to_pylist()[6:8] == ["v7", "v7"]
    assert target["ALLELE1"].to_pylist()[6:8] == ["G", "A"]

    joint = scan(directory, "joint", "--minINFO", "0.8")
    compare(target, joint, "target", [7, 8, 9])
    compare(companion, joint, "companion", [5, 6, 7, 8, 9])
    # Replay only the smaller group. The completed companion must still define the union.
    (interrupted,) = joint.glob("trait_*_target.regenie2_linear.run")
    (interrupted / "parts").rename(directory / "original")
    (interrupted / "parts").mkdir()
    manifest = interrupted / "run_manifest.json"
    state = json.loads(manifest.read_bytes())
    state.update(status="interrupted", interrupted_signal="SIGINT", committed_chunks=[])
    manifest.write_text(json.dumps(state), encoding="utf-8")
    scan(directory, "joint", "--minINFO", "0.8", resume=True)
    compare(target, joint, "target", [7, 8, 9])
    compare(companion, joint, "companion", [5, 6, 7, 8, 9])

    separate = scan(directory, "separate", "--minINFO", "0.8", "--info-scope", "per-phenotype")
    compare(target, separate, "target", [3, 4, 7, 8, 9])
    compare(companion, separate, "companion", [5, 6, 7, 8, 9])

    assert LOW < 13 / 15 < HIGH and np.float32(LOW) == np.float32(HIGH)
    below = scan(directory, "below", "--minINFO", str(LOW))
    compare(target, below, "target", [7, 8, 9])
    empty = scan(directory, "empty", "--minINFO", str(HIGH))
    compare(target, empty, "target", [])
    compare(companion, empty, "companion", [])
    outputs.validate_completed_outputs(empty, ("target", "companion"), len(TARGET_WEIGHTS))
    files = [*empty.rglob("run_manifest.json"), *empty.rglob("*.parquet")]
    snapshot = [path.read_bytes() for path in files]
    scan(directory, "empty", "--minINFO", str(LOW), resume=True, reject=True)
    assert [path.read_bytes() for path in files] == snapshot
    scan(directory, "empty", "--minINFO", str(HIGH), resume=True)
    compare(target, empty, "target", [])

    binary = read(scan(directory, "binary", firth=True), "status", list(range(1, 10)))
    assert binary["CORRECTION_METHOD"].to_pylist()[4:] == ["firth_approximate"] * 5
    assert binary["CORRECTION_STATUS"].to_pylist()[4:] == ["success"] * 5
    filtered = scan(directory, "corrected", "--minINFO", "0.8", firth=True)
    compare(binary, filtered, "status", [5, 6, 7, 8, 9])


def test_native_posterior_info(tmp_path: Path) -> None:
    """Check retained masks, thresholds, precision and resume with actual CPU output."""
    environment = dict(os.environ, JAX_PLATFORMS="cpu")
    completed = subprocess.run(
        [sys.executable, "-m", "tests.test_native_info", str(tmp_path)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=360,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


if __name__ == "__main__":
    location = Path(sys.argv[1])
    write_inputs(location)
    verify(location)
