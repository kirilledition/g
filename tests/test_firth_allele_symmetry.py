"""Exercise allele reversal through the production BGEN, Firth and Parquet paths."""

from __future__ import annotations

import json
import math
import os
import struct
import typing
import zlib

import numpy as np
import pytest

import g._core
import tests.parity.harness

if typing.TYPE_CHECKING:
    import collections.abc
    from pathlib import Path

    import polars as pl


SAMPLE_COUNT = 200


def assert_successful_binary_statistics(observed: pl.DataFrame) -> None:
    """Check stored precision before comparing successful rows with thresholds."""
    for column_name, expected_dtype in (
        ("BETA", np.float32),
        ("SE", np.float32),
        ("CHISQ", np.float64),
        ("LOG10P", np.float64),
    ):
        values = observed.get_column(column_name).to_numpy()
        assert values.dtype == expected_dtype, column_name
        assert np.all(np.isfinite(values)), column_name


def encode_variant(
    identifier: bytes,
    position: int,
    reference: bytes,
    alternate: bytes,
    probabilities: collections.abc.Sequence[tuple[int, int] | None],
    *,
    sample_count: int = SAMPLE_COUNT,
) -> bytes:
    """Encode a diploid, unphased, zlib-compressed BGEN Layout 2 record."""
    assert len(identifier) == 5
    assert len(probabilities) == sample_count
    metadata = struct.pack("<H5sH5sH2sIH", 5, identifier, 5, identifier, 2, b"22", position, 2)
    alleles = struct.pack("<I1sI1s", 1, reference, 1, alternate)
    ploidy = bytes(0x82 if pair is None else 2 for pair in probabilities)
    packed = b"".join(bytes(pair) if pair is not None else bytes(2) for pair in probabilities)
    payload = struct.pack("<IHBB", sample_count, 2, 2, 2) + ploidy + bytes([0, 8]) + packed
    compressed = zlib.compress(payload)
    return metadata + alleles + struct.pack("<II", len(compressed) + 4, len(payload)) + compressed


def write_binary_inputs(directory: Path, variants: list[bytes]) -> None:
    """Generate BGEN records and balanced traits under pytest's temporary directory."""
    header = struct.pack("<IIII4sI", 20, 20, len(variants), SAMPLE_COUNT, b"bgen", 9)
    (directory / "flip.bgen").write_bytes(header + b"".join(variants))

    samples = ["ID_1 ID_2 missing", "0 0 0"]
    phenotypes = ["FID\tIID\tnominal\tstrong"]
    covariates = ["FID\tIID\tbalance"]
    predictions = ["FID_IID"]
    # Each dosage-by-trait cell has zero covariate sum. Both traits have
    # 100 cases, so the fitted null log odds are exactly zero.
    groups = [(67, 2, 2), (13, 1, 2), (40, 1, 1), (20, 2, 2), (13, 2, 1), (47, 1, 1)]
    for size, nominal, strong in groups:
        for balance in [-1, 1] * (size // 2) + [0] * (size % 2):
            index = len(phenotypes)
            family = f"F{index:04d}"
            individual = f"S{index:04d}"
            samples.append(f"{family} {individual} 0")
            phenotypes.append(f"{family}\t{individual}\t{nominal}\t{strong}")
            covariates.append(f"{family}\t{individual}\t{balance}")
            predictions.append(f"{family}_{individual}")
    (directory / "flip.sample").write_text("\n".join(samples) + "\n", encoding="utf-8")
    (directory / "traits.tsv").write_text("\n".join(phenotypes) + "\n", encoding="utf-8")
    (directory / "covariates.tsv").write_text("\n".join(covariates) + "\n", encoding="utf-8")
    offsets = [str(chromosome) + " 0" * SAMPLE_COUNT for chromosome in range(1, 24)]
    (directory / "zero.loco").write_text("\n".join([" ".join(predictions), *offsets]) + "\n", encoding="utf-8")
    (directory / "pred.list").write_text("nominal zero.loco\nstrong zero.loco\n", encoding="utf-8")


def run_binary_firth(directory: Path, trait: str, variants: list[bytes]) -> Path:
    """Run the same native CLI entry point as the full chromosome parity tests."""
    write_binary_inputs(directory, variants)
    output = directory / "output"
    config = directory / "run.toml"
    config.write_text(
        f"""[input]
bgen = {json.dumps(str(directory / "flip.bgen"))}
sample = {json.dumps(str(directory / "flip.sample"))}
pheno_file = {json.dumps(str(directory / "traits.tsv"))}
pheno_columns = [{json.dumps(trait)}]
covar_file = {json.dumps(str(directory / "covariates.tsv"))}
covar_columns = ["balance"]
pred = {json.dumps(str(directory / "pred.list"))}

[trait]
trait_type = "binary"
bsize = 2

[binary]
fallback_method = "firth_approximate"
p_threshold = 0.05
firth_se = false

[compute]
device = {json.dumps(os.environ.get("G_REGENIE_PARITY_DEVICE", "cpu"))}
firth_batch_size = 2
firth_candidate_capacity = 2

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
    return output


# Projecting onto the null leaves dosages 0.08 and -0.12, with 67/120 vs
# 33/80 cases for nominal and 80/120 vs 20/80 for strong. The references
# maximize grouped binomial log likelihood plus half log Fisher information
# in one dimension. Both groups contribute because only 80/200 dosages vanish.
@pytest.mark.parametrize(
    ("trait", "beta", "standard_error", "chi_squared", "threshold"),
    [
        ("nominal", 2.922874918, 1.460639960, 4.075767541, 0.05),
        ("strong", 8.881958342, 1.602942123, 34.287866523, 5e-8),
    ],
)
def test_approximate_firth_is_invariant_to_allele_reversal(
    tmp_path: Path,
    trait: str,
    beta: float,
    standard_error: float,
    chi_squared: float,
    threshold: float,
) -> None:
    """Require both codings to match the dense fit and the same significance decision."""
    # Each pair encodes P(0), P(1) in units of 1/255. Swapping P(0) with
    # the implicit P(2) gives 1.8 and 2.0 instead of 0.2 and 0.0.
    forward = encode_variant(b"flipA", 100001, b"A", b"G", [(204, 51)] * 120 + [(255, 0)] * 80)
    reverse = encode_variant(b"flipB", 100002, b"G", b"A", [(0, 51)] * 120 + [(0, 0)] * 80)
    output = run_binary_firth(tmp_path, trait, [forward, reverse])
    observed = tests.parity.harness.read_direct_parquet_dataset(output).sort("ID")
    assert observed.get_column("ID").to_list() == ["flipA", "flipB"]
    assert observed.get_column("ALLELE0").to_list() == ["A", "G"]
    assert observed.get_column("ALLELE1").to_list() == ["G", "A"]
    assert observed.get_column("N").to_list() == [SAMPLE_COUNT, SAMPLE_COUNT]
    assert observed.get_column("CORRECTION_METHOD").to_list() == ["firth_approximate"] * 2
    assert observed.get_column("CORRECTION_STATUS").to_list() == ["success"] * 2
    assert_successful_binary_statistics(observed)
    np.testing.assert_allclose(observed.get_column("A1FREQ").to_numpy(), [0.06, 0.94], atol=1e-6, rtol=0)
    # The default stopping tolerance is 2.5e-4 on the gradient. The smaller
    # information at these optima is approximately 0.39.
    np.testing.assert_allclose(observed.get_column("BETA").to_numpy(), [beta, -beta], atol=1e-3, rtol=0)
    np.testing.assert_allclose(observed.get_column("SE").to_numpy(), standard_error, atol=1e-4, rtol=0)
    np.testing.assert_allclose(observed.get_column("CHISQ").to_numpy(), chi_squared, atol=2e-4, rtol=0)
    log10_p_value = observed.get_column("LOG10P").to_numpy()
    expected_log10_p_value = -math.log10(math.erfc(math.sqrt(chi_squared / 2)))
    np.testing.assert_allclose(log10_p_value, expected_log10_p_value, atol=1e-4, rtol=0)
    assert np.all(log10_p_value > np.float64(-math.log10(threshold)))


def test_approximate_firth_uses_observed_mac_and_imputed_sparsity(tmp_path: Path) -> None:
    """Isolate inclusive 50% sparsity and strict MAC < 50 in the same CLI run."""
    # At 100/200 nonzeros only the 67/100 carrier group contributes. Mask
    # two cases with zero balance (one per group) and there are 99/198
    # observed nonzeros, but 101/200 after imputation. The fit must now
    # include 66/99 and 32/99 cases at projected dosages +0.1 and -0.1.
    half: list[tuple[int, int] | None] = [(204, 51)] * 100 + [(255, 0)] * 100
    imputed = half.copy()
    imputed[66] = imputed[152] = None

    # Of 198 observations, 32/50 carriers and 68/148 noncarriers are cases.
    # Reducing the last two carrier dosages by 1/255 each gives MAC < 50
    # even though the sum after imputation exceeds 50. Only this row uses
    # the carrier subset. The other has observed MAC exactly 50.
    boundary: list[tuple[int, int] | None] = [(0, 255)] * 32 + [(255, 0)] * 48 + [(0, 255)] * 18
    boundary.extend([None, None])
    boundary.extend([(255, 0)] * 100)
    below = boundary.copy()
    below[96] = below[97] = (1, 254)
    variants = [
        encode_variant(b"half0", 100003, b"A", b"G", half),
        encode_variant(b"imput", 100004, b"A", b"G", imputed),
        encode_variant(b"mac49", 100005, b"A", b"G", below),
        encode_variant(b"mac50", 100006, b"A", b"G", boundary),
    ]
    output = run_binary_firth(tmp_path, "nominal", variants)
    observed = tests.parity.harness.read_direct_parquet_dataset(output).sort("GENPOS")
    assert observed.get_column("ID").to_list() == ["half0", "imput", "mac49", "mac50"]
    assert observed.get_column("N").to_list() == [200, 198, 198, 198]
    assert observed.get_column("CORRECTION_METHOD").to_list() == ["firth_approximate"] * 4
    assert observed.get_column("CORRECTION_STATUS").to_list() == ["success"] * 4
    assert_successful_binary_statistics(observed)
    frequencies = [0.05, 0.05, (50 - 2 / 255) / 396, 50 / 396]
    np.testing.assert_allclose(observed.get_column("A1FREQ").to_numpy(), frequencies, atol=1e-6, rtol=0)
    expected_beta = [7.005821590, 7.120513352, 0.754710461, 0.727564124]
    expected_chi_squared = [11.672156186, 23.710920892, 3.900489376, 4.862601346]
    np.testing.assert_allclose(observed.get_column("BETA").to_numpy(), expected_beta, atol=1.5e-3, rtol=0)
    np.testing.assert_allclose(observed.get_column("CHISQ").to_numpy(), expected_chi_squared, atol=2e-4, rtol=0)
