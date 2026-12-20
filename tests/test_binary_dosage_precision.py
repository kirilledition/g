"""Preserve the sign of a one-unit BGEN dosage change through the native binary pipeline."""

from __future__ import annotations

import json
import math
import os
import struct
import typing
import zlib

import numpy as np
import polars as pl
import pytest

import g._core

if typing.TYPE_CHECKING:
    from pathlib import Path

SAMPLE_COUNT = 516
THRESHOLD = 0.05


def encode_pair(records: list[bytes], label: str, bits: int, step: int) -> None:
    """Perturb the last heterozygote, then exchange the two homozygote probabilities."""
    maximum = (1 << bits) - 1
    probability_pair = struct.Struct("<BB" if bits == 8 else "<II")
    header = struct.pack("<IHBB", SAMPLE_COUNT, 2, 2, 2) + bytes([2]) * SAMPLE_COUNT + bytes([0, bits])
    for suffix, reference, alternate in (("A", b"A", b"G"), ("B", b"G", b"A")):
        identifier = (label + suffix).encode("ascii")
        position = 100001 + len(records)
        metadata = struct.pack("<H5sH5sH2sIH", 5, identifier, 5, identifier, 2, b"22", position, 2)
        alleles = struct.pack("<I1sI1s", 1, reference, 1, alternate)
        # Store P(0), P(1). The implicit P(2) receives the remaining probability.
        homozygote = probability_pair.pack(maximum if suffix == "A" else 0, 0)
        heterozygote = probability_pair.pack(0, maximum)
        group = homozygote * 2 + heterozygote * 2
        final_step = step if suffix == "A" else -step
        last = probability_pair.pack(int(final_step < 0), maximum - 1)
        payload = header + group * 128 + homozygote * 2 + heterozygote + last
        compressed = zlib.compress(payload)
        records.append(metadata + alleles + struct.pack("<II", len(compressed) + 4, len(payload)) + compressed)


def write_inputs(directory: Path) -> None:
    """Use an intercept, zero offsets and complementary balanced case assignments."""
    records: list[bytes] = []
    encode_pair(records, "byte", 8, -1)
    encode_pair(records, "less", 32, -1)
    encode_pair(records, "more", 32, 1)
    header = struct.pack("<IIII4sI", 20, 20, len(records), SAMPLE_COUNT, b"bgen", 9)
    (directory / "input.bgen").write_bytes(header + b"".join(records))
    samples = ["ID_1 ID_2 missing", "0 0 0"]
    phenotypes = ["FID\tIID\tforward\tinverse"]
    predictions = ["FID_IID"]
    for index in range(SAMPLE_COUNT):
        samples.append(f"F{index} S{index} 0")
        phenotypes.append(f"F{index}\tS{index}\t{2 - index % 2}\t{1 + index % 2}")
        predictions.append(f"F{index}_S{index}")
    (directory / "input.sample").write_text("\n".join(samples) + "\n", encoding="utf-8")
    (directory / "traits.tsv").write_text("\n".join(phenotypes) + "\n", encoding="utf-8")
    (directory / "zero.loco").write_text(" ".join(predictions) + "\n22" + " 0" * SAMPLE_COUNT + "\n", encoding="utf-8")
    (directory / "pred.list").write_text("forward zero.loco\ninverse zero.loco\n", encoding="utf-8")


@pytest.mark.parametrize("firth", [False, True], ids=["score", "firth-screen"])
@pytest.mark.parametrize("width", [2, 4], ids=["separate-widths", "mixed-and-padded"])
def test_binary_dosage_preserves_one_step_score_sign(tmp_path: Path, width: int, *, firth: bool) -> None:
    """Require the exact score sign in both allele orders and both trait directions."""
    write_inputs(tmp_path)
    output = tmp_path / "output"
    config = tmp_path / "run.toml"
    config.write_text(
        f"""[input]
bgen = {json.dumps(str(tmp_path / "input.bgen"))}
sample = {json.dumps(str(tmp_path / "input.sample"))}
pheno_file = {json.dumps(str(tmp_path / "traits.tsv"))}
pheno_columns = ["forward", "inverse"]
pred = {json.dumps(str(tmp_path / "pred.list"))}

[trait]
trait_type = "binary"
bsize = {width}

[binary]
fallback_method = "{"firth_approximate" if firth else "score_only"}"
{f"p_threshold = {THRESHOLD}" if firth else ""}

[compute]
device = {json.dumps(os.environ.get("G_REGENIE_PARITY_DEVICE", "cpu"))}
firth_batch_size = 2
firth_candidate_capacity = 4

[output]
out = {json.dumps(str(output))}
output_run_directory = {json.dumps(str(output))}
writer_threads = 1
resume = false

[diagnostics]
telemetry = "off"
""",
        encoding="utf-8",
    )
    result = g._core.cli.run(["regenie", "--config", str(config)])
    assert result.exit_code == 0, "".join((*result.stderr_chunks, *result.stdout_chunks))
    for number, trait in enumerate(("forward", "inverse"), start=1):
        run = output / f"trait_{number:04d}_{trait}.regenie2_binary.run"
        rows = pl.read_parquet(run / "parts" / "*.parquet").sort("GENPOS")
        assert rows["CHROM"].to_list() == ["22"] * 6
        assert rows["GENPOS"].to_list() == list(range(100001, 100007))
        assert rows["ID"].to_list() == ["byteA", "byteB", "lessA", "lessB", "moreA", "moreB"]
        assert rows["ALLELE0"].to_list() == ["A", "G"] * 3
        assert rows["ALLELE1"].to_list() == ["G", "A"] * 3
        assert rows["N"].to_list() == [SAMPLE_COUNT] * 6
        assert rows["CORRECTION_METHOD"].to_list() == ["score"] * 6
        assert rows["CORRECTION_STATUS"].to_list() == ["success"] * 6
        assert np.isfinite(rows.select("BETA", "SE", "CHISQ", "LOG10P").to_numpy()).all()
        assert (rows["SE"] > 0).all()
        assert (rows["LOG10P"] < -math.log10(THRESHOLD)).all()
        # Each (0, 0, 1, 1) group cancels against residuals (+1, -1, +1, -1) / 2.
        # Only the final control changes, so 2 * (2**bits - 1) * U is exactly -step.
        signs = np.array([1, -1, 1, -1, -1, 1]) * (1 if trait == "forward" else -1)
        np.testing.assert_array_equal(np.sign(rows["BETA"].to_numpy()), signs, err_msg=trait)
        assert (rows["CHISQ"] > 0).all()
