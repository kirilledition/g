"""Exercise per-phenotype quantitative scores with equal-sized, overlapping samples."""

from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import sys
import typing

import pyarrow.parquet as pq
import pytest

import tests.test_firth_allele_symmetry as bgen_fixture

if typing.TYPE_CHECKING:
    from pathlib import Path


def write_inputs(directory: Path) -> None:
    """Shuffle five balanced blocks and retain blocks 0-2 for Y1 and 2-4 for Y2."""
    order = list(range(240))
    random.Random(20261220).shuffle(order)
    samples = ["ID_1 ID_2 missing", "0 0 0"]
    phenotypes = ["FID\tIID\tY1\tY2"]
    covariates = ["FID\tIID\tbalance"]
    probabilities: list[tuple[int, int]] = []
    for index in order:
        block, offset = divmod(index, 48)
        dosage = int(offset >= 28) + int(offset >= 44)
        probabilities.append(((255, 0), (0, 255), (0, 0))[dosage])
        balance = 1 if offset % 2 == 0 else -1
        noise = 1 if offset % 4 < 2 else -1
        other_noise = 1 if offset % 4 in (0, 3) else -1
        first = noise + 0.28125 * (dosage - 0.5)
        second = other_noise - 0.125 * (dosage - 0.5) + 0.25 * balance
        samples.append(f"F{index:03} I{index:03} 0")
        pair = f"F{index:03}\tI{index:03}"
        covariates.append(f"{pair}\t{balance}")
        phenotypes.append(f"{pair}\t{first if block <= 2 else 'NA'}\t{second if block >= 2 else 'NA'}")

    variant = bgen_fixture.encode_variant(b"toy01", 100001, b"A", b"G", probabilities, sample_count=len(order))
    header = struct.pack("<IIII4sI", 20, 20, 1, len(order), b"bgen", 9)
    (directory / "input.bgen").write_bytes(header + variant)
    (directory / "input.sample").write_text("\n".join(samples) + "\n")
    (directory / "traits.tsv").write_text("\n".join(phenotypes) + "\n")
    (directory / "covariates.tsv").write_text("\n".join(covariates) + "\n")
    identifiers = " ".join(f"F{index:03}_I{index:03}" for index in order)
    for trait, center in (("Y1", 1), ("Y2", 3)):
        offsets = " ".join(str((index // 48 - center) / 16) for index in order)
        (directory / f"{trait}.loco").write_text(f"FID_IID {identifiers}\n22 {offsets}\n")


def sample_fingerprint(run: Path) -> str:
    """Read the ordered selection from the completed native execution plan."""
    manifest = json.loads((run / "run_manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["runtime"]["device"] == os.environ.get("G_REGENIE_PARITY_DEVICE", "cpu")
    fingerprint = manifest["execution_plan"]["sample_set_fingerprint"]
    assert isinstance(fingerprint, str) and len(fingerprint) == 64
    return fingerprint


def test_quantitative_score_is_independent_of_neighbor_mask(tmp_path: Path) -> None:
    """Keep Y1 unchanged when Y2 shares only 48 of its 144 observations."""
    write_inputs(tmp_path)
    device = os.environ.get("G_REGENIE_PARITY_DEVICE", "cpu")
    command = [sys.executable, "-c", "import g.cli\ng.cli.main()", "batch"]
    for name, traits in (("alone", ["Y1"]), ("joint", ["Y1", "Y2"])):
        (tmp_path / f"{name}.list").write_text("".join(f"{trait} {trait}.loco\n" for trait in traits))
        configuration = tmp_path / f"{name}.toml"
        configuration.write_text(
            f"""[input]
bgen = "input.bgen"
sample = "input.sample"
pheno_file = "traits.tsv"
pheno_columns = {json.dumps(traits)}
covar_file = "covariates.tsv"
covar_columns = ["balance"]
pred = "{name}.list"
[trait]
trait_type = "quantitative"
bsize = 1
[compute]
device = {json.dumps(device)}
cpu_threads = 1
multi_phenotype_sample_mode = "per-phenotype"
[output]
out = "{name}"
output_run_directory = "{name}"
writer_threads = 1
[diagnostics]
telemetry = "off"
"""
        )
        command.extend(["--config", str(configuration)])

    completed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    first = "trait_0001_Y1.regenie2_linear.run"
    second = "trait_0002_Y2.regenie2_linear.run"
    target_mask = sample_fingerprint(tmp_path / "alone" / first)
    assert target_mask == sample_fingerprint(tmp_path / "joint" / first)
    assert target_mask != sample_fingerprint(tmp_path / "joint" / second)
    alone = pq.read_table(tmp_path / "alone" / first / "parts")
    joint = pq.read_table(tmp_path / "joint" / first / "parts")
    neighbor = pq.read_table(tmp_path / "joint" / second / "parts")
    assert alone.equals(joint)
    assert alone["N"].to_pylist() == neighbor["N"].to_pylist() == [144]
    assert neighbor["BETA"].to_pylist() == [-0.125]
    assert alone["ID"].to_pylist() == ["toy01"]
    assert alone["CORRECTION_METHOD"].to_pylist() == ["score"]
    assert alone["CORRECTION_STATUS"].to_pylist() == ["success"]
    assert alone["A1FREQ"].to_pylist() == [0.25]
    assert alone["BETA"].to_pylist() == [0.28125]
    assert alone["SE"].to_pylist() == pytest.approx([0.132305], rel=0, abs=5e-7)
    assert alone["CHISQ"].to_pylist() == pytest.approx([4.51891], rel=0, abs=2e-6)
    significance = 10.0 ** -alone["LOG10P"][0].as_py()
    assert significance == pytest.approx(0.033522, rel=0, abs=5e-7)
    assert 5e-8 < significance < 0.05
