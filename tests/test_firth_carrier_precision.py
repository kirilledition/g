"""Check the Firth carrier cutoff through native BGEN decoding and Parquet output."""

from __future__ import annotations

import json
import math
import os
import struct
import typing
import zlib
from dataclasses import dataclass

import numpy as np
import pytest

import g._core
import tests.numerical
import tests.parity.harness
import tests.test_firth_allele_symmetry as symmetry

if typing.TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt


IMPUTATION_SAMPLE_COUNT = 80_140


def append_variant_pair(
    records: list[bytes], label: str, first_position: int, bits: int, numerators: npt.NDArray[np.int64]
) -> None:
    """Encode the same diploid calls in two allele orders, using -1 for missing calls."""
    maximum = (1 << bits) - 1
    missing = numerators == -1
    ploidy = np.where(missing, 0x82, 2).astype(np.uint8).tobytes()
    header = struct.pack("<IHBB", numerators.size, 2, 2, 2) + ploidy + bytes([0, bits])
    probabilities = np.zeros((numerators.size, 2), dtype=f"<u{bits // 8}")
    probabilities[:, 1] = np.where(missing, 0, numerators)
    for suffix, reference, alternate in (("A", b"A", b"G"), ("B", b"G", b"A")):
        identifier = (label + suffix).encode("ascii")
        assert len(identifier) == 5
        metadata = struct.pack("<H5sH5sH2sIH", 5, identifier, 5, identifier, 2, b"22", first_position + len(records), 2)
        alleles = struct.pack("<I1sI1s", 1, reference, 1, alternate)
        # Swap P(0) and the implicit P(2). P(1) and all missingness flags stay fixed.
        probabilities[:, 0] = np.where(missing, 0, maximum - numerators) if suffix == "A" else 0
        payload = header + probabilities.tobytes()
        compressed = zlib.compress(payload)
        records.append(metadata + alleles + struct.pack("<II", len(compressed) + 4, len(payload)) + compressed)


def direct_dosage_variants() -> list[bytes]:
    """Include 32-bit dosage cancellation, adjacent 16-bit calls and uncorrected score controls."""
    records: list[bytes] = []
    for label, bits, cases, near_cutoff in (
        ("edge", 32, 60, 429490),
        ("lowr", 32, 60, 214748),
        ("uppr", 32, 60, 858993),
        ("marg", 32, 50, 429490),
        ("ctrl", 32, 50, 214748),
        ("high", 32, 50, 858993),
        ("belo", 16, 60, 6),
        ("abov", 16, 60, 7),
        ("safe", 8, 44, 0),
        ("stay", 16, 44, 6),
        ("weak", 32, 44, 429490),
    ):
        # Exactly 80 samples have dosage 0.2. Twenty other samples lie near 1e-4.
        # 429490 / (2**32 - 1) is below the cutoff, even though subtracting
        # the rounded alternate dosage from two would put it above.
        numerators = np.zeros(symmetry.SAMPLE_COUNT, dtype=np.int64)
        numerators[:cases] = ((1 << bits) - 1) // 5
        numerators[80 : 160 - cases] = ((1 << bits) - 1) // 5
        start = 100 if cases == 60 else 120
        numerators[start : start + 20] = near_cutoff
        append_variant_pair(records, label, 200001, bits, numerators)
    return records


def write_imputation_inputs(directory: Path) -> None:
    """Place eight heterozygotes and a varying number of missing calls around the carrier cutoff."""
    records: list[bytes] = []
    for label, missing in (("edg", 138), ("low", 28), ("hig", 238)):
        for cases in (4, 5, 6, 8):
            numerators = np.zeros(IMPUTATION_SAMPLE_COUNT, dtype=np.int64)
            numerators[8 - cases : 16 - cases] = 255
            numerators[12 : 12 + missing] = -1
            append_variant_pair(records, f"{label}{cases}", 300001, 8, numerators)
    header = struct.pack("<IIII4sI", 20, 20, len(records), IMPUTATION_SAMPLE_COUNT, b"bgen", 9)
    (directory / "flip.bgen").write_bytes(header + b"".join(records))

    # Both covariate strata have 20% cases. The first 40 participants include
    # all eight carriers and the first 28 missing calls.
    samples = ["ID_1 ID_2 missing", "0 0 0"]
    phenotypes = ["FID\tIID\tstrong"]
    covariates = ["FID\tIID\tbalance"]
    predictions = ["FID_IID"]
    for index in range(IMPUTATION_SAMPLE_COUNT):
        family, individual = f"F{index:06d}", f"S{index:06d}"
        case = index < 8 or (index >= 40 and index % 5 == 0)
        samples.append(f"{family} {individual} 0")
        phenotypes.append(f"{family}\t{individual}\t{2 if case else 1}")
        covariates.append(f"{family}\t{individual}\t{int(index < 40)}")
        predictions.append(f"{family}_{individual}")
    offsets = [str(chromosome) + " 0" * IMPUTATION_SAMPLE_COUNT for chromosome in range(1, 24)]
    (directory / "flip.sample").write_text("\n".join(samples) + "\n", encoding="utf-8")
    (directory / "traits.tsv").write_text("\n".join(phenotypes) + "\n", encoding="utf-8")
    (directory / "covariates.tsv").write_text("\n".join(covariates) + "\n", encoding="utf-8")
    (directory / "zero.loco").write_text("\n".join([" ".join(predictions), *offsets]) + "\n", encoding="utf-8")
    (directory / "pred.list").write_text("strong zero.loco\n", encoding="utf-8")


@dataclass(frozen=True)
class ReferencePair:
    """One forward row shared with its reversed counterpart before changing the effect sign."""

    label: str
    observed: int
    frequency: float
    beta: float
    standard_error: float
    chi_squared: float
    log10_p_value: float
    score_log10_p_value: float


def assert_native_pairs(output: Path, first_position: int, pairs: list[ReferencePair]) -> None:
    """Check every key, correction, statistic and threshold against the pinned upstream rows."""
    observed = tests.parity.harness.read_direct_parquet_dataset(output)
    workflow = tests.parity.harness.load_golden_metadata().workflow_by_identifier("binary_approximate_firth")
    assert observed.height == 2 * len(pairs)
    symmetry.assert_successful_binary_statistics(observed)
    for index, pair in enumerate(pairs):
        rows = observed.slice(2 * index, 2)
        position = first_position + 2 * index
        assert rows.get_column("CHROM").to_list() == ["22", "22"]
        assert rows.get_column("GENPOS").to_list() == [position, position + 1]
        assert rows.get_column("ID").to_list() == [pair.label + "A", pair.label + "B"]
        assert rows.get_column("ALLELE0").to_list() == ["A", "G"]
        assert rows.get_column("ALLELE1").to_list() == ["G", "A"]
        assert rows.get_column("N").to_list() == [pair.observed] * 2
        assert math.isfinite(pair.score_log10_p_value) and math.isfinite(pair.log10_p_value)
        selected = pair.score_log10_p_value > -math.log10(tests.parity.harness.FIRTH_P_VALUE_THRESHOLD)
        assert rows.get_column("CORRECTION_METHOD").to_list() == ["firth_approximate" if selected else "score"] * 2
        assert rows.get_column("CORRECTION_STATUS").to_list() == ["success", "success"]
        for threshold in tests.parity.harness.SIGNIFICANCE_P_VALUE_THRESHOLDS:
            boundary = np.float64(-math.log10(threshold))
            decisions = rows.get_column("LOG10P").to_numpy() > boundary
            assert decisions.tolist() == [pair.log10_p_value > boundary] * 2, (pair.label, threshold)
        expected = {
            "A1FREQ": [pair.frequency, 1.0 - pair.frequency],
            "BETA": [pair.beta, -pair.beta],
            "SE": [pair.standard_error] * 2,
            "CHISQ": [pair.chi_squared] * 2,
            "LOG10P": [pair.log10_p_value] * 2,
        }
        for limit in workflow.tolerances:
            tests.numerical.assert_absolute_difference_less_than(
                rows.get_column(limit.observed_column).to_numpy(),
                expected[limit.baseline_column],
                limit.absolute_tolerance,
            )


# Frozen REGENIE v4.1 and v4.1.3 Step 2 with --ref-first --bt --cc12 --minMAC 0.5,
# zero LOCO and balance as the covariate. The last column is from the score-only
# run. The preceding statistics use --firth --approx --pThresh 0.05.
def test_carrier_precision_at_multiple_bgen_widths(tmp_path: Path) -> None:
    """Preserve the carrier subset and the signs of both corrected and score-only effects."""
    output = symmetry.run_binary_firth(tmp_path, "strong", direct_dosage_variants())
    assert_native_pairs(
        output,
        200001,
        [
            ReferencePair("edge", 200, 0.040005, 9.01927, 2.14309, 20.6463, 5.25773, 8.10743),
            ReferencePair("lowr", 200, 0.0400025, 9.01889, 2.143, 20.6463, 5.25773, 8.10867),
            ReferencePair("uppr", 200, 0.04001, 11.2771, 2.16106, 33.681, 8.18754, 8.10495),
            ReferencePair("marg", 200, 0.040005, 4.20168, 1.92307, 4.98971, 1.59349, 2.41211),
            ReferencePair("ctrl", 200, 0.0400025, 4.2015, 1.92299, 4.98971, 1.59349, 2.41094),
            ReferencePair("high", 200, 0.04001, 1.24477, 1.77309, 0.499519, 0.31902, 2.41443),
            ReferencePair("belo", 200, 0.0400046, 9.0192, 2.14308, 20.6463, 5.25773, 8.10764),
            ReferencePair("abov", 200, 0.0400053, 11.2769, 2.16074, 33.6911, 8.1898, 8.10726),
            ReferencePair("safe", 200, 0.04, 1.66667, 1.44338, 1.33333, 0.605175, 0.605175),
            ReferencePair("stay", 200, 0.0400046, 1.66883, 1.44349, 1.33659, 0.606186, 0.606186),
            ReferencePair("weak", 200, 0.040005, 1.66903, 1.4435, 1.33689, 0.606279, 0.606279),
        ],
    )


@pytest.mark.phase1_parity
def test_imputed_carrier_precision_at_eight_bits(tmp_path: Path) -> None:
    """Reproduce the 80,140-sample imputation boundary outside the fast test suite."""
    write_imputation_inputs(tmp_path)
    output = tmp_path / "output"
    config = tmp_path / "run.toml"
    config.write_text(
        f"""[input]
bgen = {json.dumps(str(tmp_path / "flip.bgen"))}
sample = {json.dumps(str(tmp_path / "flip.sample"))}
pheno_file = {json.dumps(str(tmp_path / "traits.tsv"))}
pheno_columns = ["strong"]
covar_file = {json.dumps(str(tmp_path / "covariates.tsv"))}
covar_columns = ["balance"]
pred = {json.dumps(str(tmp_path / "pred.list"))}

[trait]
trait_type = "binary"
bsize = 24

[binary]
fallback_method = "firth_approximate"
p_threshold = 0.05
firth_se = false

[compute]
device = {json.dumps(os.environ.get("G_REGENIE_PARITY_DEVICE", "cpu"))}
firth_candidate_capacity = 24
firth_batch_size = 4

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
    # With 80,002 or 80,112 observed calls, 8 / N lies below the carrier threshold.
    # Only the 79,902-observation controls should count the imputed samples.
    assert_native_pairs(
        output,
        300001,
        [
            ReferencePair("edg4", 80002, 4.99988e-5, 1.67671, 0.883961, 3.77612, 1.28409, 1.75147),
            ReferencePair("edg5", 80002, 4.99988e-5, 2.24176, 0.906635, 6.90673, 2.06615, 3.10769),
            ReferencePair("edg6", 80002, 4.99988e-5, 2.87126, 0.986794, 10.9825, 3.03632, 4.86198),
            ReferencePair("edg8", 80002, 4.99988e-5, 5.21865, 1.92963, 23.1204, 5.81769, 9.59523),
            ReferencePair("low4", 80112, 4.99301e-5, 1.67671, 0.883961, 3.77612, 1.28409, 1.75147),
            ReferencePair("low5", 80112, 4.99301e-5, 2.24176, 0.906635, 6.90673, 2.06615, 3.10769),
            ReferencePair("low6", 80112, 4.99301e-5, 2.87126, 0.986794, 10.9825, 3.03632, 4.86198),
            ReferencePair("low8", 80112, 4.99301e-5, 5.21864, 1.92963, 23.1204, 5.81769, 9.59523),
            ReferencePair("hig4", 79902, 5.00613e-5, 2.24392, 0.859589, 7.58895, 2.23116, 1.75147),
            ReferencePair("hig5", 79902, 5.00613e-5, 2.81647, 0.923298, 11.6258, 3.18679, 3.10769),
            ReferencePair("hig6", 79902, 5.00613e-5, 3.52484, 1.06151, 16.6712, 4.35212, 4.86198),
            ReferencePair("hig8", 79902, 5.00613e-5, 13.1654, 6.93335, 33.2444, 8.09005, 9.59523),
        ],
    )
