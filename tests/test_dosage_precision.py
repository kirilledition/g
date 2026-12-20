"""Preserve one BGEN probability step through the binary and quantitative pipelines."""

from __future__ import annotations

import enum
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
TRAITS = ("forward", "inverse")


class BinaryMethod(enum.StrEnum):
    SCORE_ONLY = "score_only"
    FIRTH_APPROXIMATE = "firth_approximate"


def append_record(records: list[bytes], identifier: bytes, reference: bytes, alternate: bytes, payload: bytes) -> None:
    """Append one diploid Layout 2 record with its ordered allele labels."""
    position = 100001 + len(records)
    metadata = struct.pack("<H5sH5sH2sIH", 5, identifier, 5, identifier, 2, b"22", position, 2)
    alleles = struct.pack("<I1sI1s", 1, reference, 1, alternate)
    compressed = zlib.compress(payload)
    records.append(metadata + alleles + struct.pack("<II", len(compressed) + 4, len(payload)) + compressed)


def encode_pair(records: list[bytes], label: str, bits: int, step: int) -> None:
    """Perturb the last heterozygote, then exchange the two homozygote probabilities."""
    maximum = (1 << bits) - 1
    probability_pair = struct.Struct("<BB" if bits == 8 else "<II")
    header = struct.pack("<IHBB", SAMPLE_COUNT, 2, 2, 2) + bytes([2]) * SAMPLE_COUNT + bytes([0, bits])
    for suffix, reference, alternate in (("A", b"A", b"G"), ("B", b"G", b"A")):
        identifier = (label + suffix).encode("ascii")
        # Store P(0), P(1). The implicit P(2) receives the remaining probability.
        homozygote = probability_pair.pack(maximum if suffix == "A" else 0, 0)
        heterozygote = probability_pair.pack(0, maximum)
        group = homozygote * 2 + heterozygote * 2
        final_step = step if suffix == "A" else -step
        last = probability_pair.pack(int(final_step < 0), maximum - 1)
        payload = header + group * 128 + homozygote * 2 + heterozygote + last
        append_record(records, identifier, reference, alternate, payload)


def write_inputs(directory: Path, traits: tuple[str, ...]) -> None:
    """Use an intercept, zero offsets and complementary balanced phenotypes."""
    records: list[bytes] = []
    encode_pair(records, "byte", 8, -1)
    encode_pair(records, "less", 32, -1)
    encode_pair(records, "more", 32, 1)
    phenotypes = ["FID\tIID\tforward\tinverse"]
    phenotypes.extend(f"F{index}\tS{index}\t{2 - index % 2}\t{1 + index % 2}" for index in range(SAMPLE_COUNT))
    write_panel(directory, traits, records, phenotypes)


def write_panel(directory: Path, traits: tuple[str, ...], records: list[bytes], phenotypes: list[str]) -> None:
    """Write the variants, aligned subjects and zero chromosome offsets."""
    sample_count = len(phenotypes) - 1
    header = struct.pack("<IIII4sI", 20, 20, len(records), sample_count, b"bgen", 9)
    (directory / "input.bgen").write_bytes(header + b"".join(records))
    samples = ["ID_1 ID_2 missing", "0 0 0"]
    predictions = ["FID_IID"]
    for index in range(sample_count):
        samples.append(f"F{index} S{index} 0")
        predictions.append(f"F{index}_S{index}")
    (directory / "input.sample").write_text("\n".join(samples) + "\n", encoding="utf-8")
    (directory / "traits.tsv").write_text("\n".join(phenotypes) + "\n", encoding="utf-8")
    (directory / "zero.loco").write_text(" ".join(predictions) + "\n22" + " 0" * sample_count + "\n", encoding="utf-8")
    (directory / "pred.list").write_text("".join(f"{trait} zero.loco\n" for trait in traits), encoding="utf-8")


def run_dosage_scores(
    tmp_path: Path,
    width: int,
    traits: tuple[str, ...],
    binary_method: BinaryMethod | None,
) -> dict[str, pl.DataFrame]:
    """Run the native CLI and load the committed scores for each trait."""
    binary_options = ""
    binary_compute = ""
    if binary_method is not None:
        binary_options = f'[binary]\nfallback_method = "{binary_method}"\n'
        binary_compute = "firth_batch_size = 2\nfirth_candidate_capacity = 4"
        if binary_method is BinaryMethod.FIRTH_APPROXIMATE:
            binary_options += f"p_threshold = {THRESHOLD}\n"
    device = os.environ.get("G_REGENIE_PARITY_DEVICE", "cpu")
    output = tmp_path / "output"
    config = tmp_path / "run.toml"
    config.write_text(
        f"""[input]
bgen = {json.dumps(str(tmp_path / "input.bgen"))}
sample = {json.dumps(str(tmp_path / "input.sample"))}
pheno_file = {json.dumps(str(tmp_path / "traits.tsv"))}
pheno_columns = {json.dumps(traits)}
pred = {json.dumps(str(tmp_path / "pred.list"))}

[trait]
trait_type = "{"binary" if binary_method else "quantitative"}"
bsize = {width}

{binary_options}
[compute]
device = {json.dumps(device)}
{binary_compute}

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
    model = "binary" if binary_method else "linear"
    scores: dict[str, pl.DataFrame] = {}
    for number, trait in enumerate(traits, start=1):
        run = output / f"trait_{number:04d}_{trait}.regenie2_{model}.run"
        manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "completed"
        assert manifest["runtime"]["device"] == device
        assert manifest["execution_plan"]["chunk_size"] == width
        scores[trait] = pl.read_parquet(run / "parts" / "*.parquet").sort("GENPOS")
    return scores


def check_dosage_scores(
    tmp_path: Path,
    width: int,
    traits: tuple[str, ...],
    binary_method: BinaryMethod | None,
) -> None:
    """Check each trait's signed scores in Parquet."""
    write_inputs(tmp_path, traits)
    for trait, rows in run_dosage_scores(tmp_path, width, traits, binary_method).items():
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
        # Only the last dosage changes, so 2 * (2**bits - 1) * U is exactly -step.
        signs = np.array([1, -1, 1, -1, -1, 1]) * (1 if trait == "forward" else -1)
        np.testing.assert_array_equal(np.sign(rows["BETA"].to_numpy()), signs, err_msg=trait)
        assert (rows["CHISQ"] > 0).all()


@pytest.mark.parametrize("firth", [False, True], ids=["score", "firth-screen"])
@pytest.mark.parametrize("width", [2, 4], ids=["separate-widths", "mixed-and-padded"])
def test_binary_dosage_preserves_one_step_score_sign(tmp_path: Path, width: int, *, firth: bool) -> None:
    """Require the exact score sign in both allele orders and both trait directions."""
    method = BinaryMethod.FIRTH_APPROXIMATE if firth else BinaryMethod.SCORE_ONLY
    check_dosage_scores(tmp_path, width, TRAITS, method)


@pytest.mark.parametrize("traits", [("forward",), TRAITS], ids=["single", "pair"])
@pytest.mark.parametrize("width", [2, 4], ids=["separate-widths", "mixed-and-padded"])
def test_quantitative_dosage_preserves_one_step_score_sign(tmp_path: Path, width: int, traits: tuple[str, ...]) -> None:
    """Require the exact score sign for a quantitative trait alone and with its inverse."""
    check_dosage_scores(tmp_path, width, traits, binary_method=None)


def test_quantitative_dosage_preserves_variance_floor_in_both_allele_orders(tmp_path: Path) -> None:
    """Keep both orientations on the same side of the configured float32 variance floor."""
    sample_count = 8
    maximum = (1 << 32) - 1
    center = 305_152
    header = struct.pack("<IHBB", sample_count, 2, 2, 2) + bytes([2]) * sample_count + bytes([0, 32])
    records: list[bytes] = []
    for label, last in (("lo09", 9), ("hi10", 10)):
        offsets = (303_700, 172, 10, last)
        counts = [center + sign * offset for offset in offsets for sign in (1, -1)]
        # The intercept removes the center exactly. The two squared norms scaled
        # by maximum**2 are 184467439530 and 184467439568, bracketing 184467439530.10065.
        squared_norm = 2 * sum(offset**2 for offset in offsets)
        assert (squared_norm > float(np.float32(1e-8)) * maximum**2) == (last == 10)
        for suffix, reference, alternate in (("A", b"A", b"G"), ("B", b"G", b"A")):
            pairs = b"".join(struct.pack("<II", maximum - count if suffix == "A" else 0, count) for count in counts)
            append_record(records, (label + suffix).encode("ascii"), reference, alternate, header + pairs)

    phenotypes = ["FID\tIID\tforward"]
    phenotypes.extend(f"F{index}\tS{index}\t{1 - 2 * (index % 2)}" for index in range(sample_count))
    write_panel(tmp_path, ("forward",), records, phenotypes)
    rows = run_dosage_scores(tmp_path, 4, ("forward",), binary_method=None)["forward"]
    assert rows["ID"].to_list() == ["lo09A", "lo09B", "hi10A", "hi10B"]
    assert rows["ALLELE0"].to_list() == ["A", "G"] * 2
    assert rows["ALLELE1"].to_list() == ["G", "A"] * 2
    assert rows["N"].to_list() == [sample_count] * 4
    assert rows["CORRECTION_METHOD"].to_list() == ["score"] * 4
    assert rows["CORRECTION_STATUS"].to_list() == ["failed", "failed", "success", "success"]
    statistics = rows.select("BETA", "SE", "CHISQ", "LOG10P").to_numpy()
    assert np.isnan(statistics[:2]).all()
    assert np.isfinite(statistics[2:]).all()
    np.testing.assert_array_equal(np.sign(rows["BETA"].to_numpy()[2:]), [1, -1])
