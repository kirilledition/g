"""Quantitative score diagnostics across the real JAX, native and Parquet path."""

from __future__ import annotations

import enum
import json
import os
import subprocess
import sys
import typing

import numpy as np
import pyarrow.parquet as pq
import pytest

import tests.test_native_cli_interruptions as native_fixture
import tests.test_native_cli_resume_startup as native_startup

if typing.TYPE_CHECKING:
    from pathlib import Path


class PrecisionCase(enum.StrEnum):
    """Input whose signal would change if the reader rounded to float32."""

    BASELINE = "baseline"
    PHENOTYPE = "phenotype"
    COVARIATE = "covariate"
    PREDICTION = "prediction"


@pytest.mark.parametrize("precision_case", list(PrecisionCase))
def test_quantitative_score_status_reaches_parquet(tmp_path: Path, precision_case: PrecisionCase) -> None:
    """Keep a valid variant and a monomorphic variant distinguishable on disk."""
    configuration_path = native_fixture.write_native_inputs(tmp_path)
    device = os.environ.get("G_REGENIE_PARITY_DEVICE", "cpu")
    configuration = configuration_path.read_text(encoding="utf-8")
    configuration_path.write_text(
        configuration.replace("[compute]\n", f"[compute]\ndevice = {json.dumps(device)}\n"),
        encoding="utf-8",
    )
    if precision_case == PrecisionCase.PHENOTYPE:
        (tmp_path / "phenotypes.tsv").write_text(
            "FID\tIID\ttrait\nf1\ti1\t100000000\nf2\ti2\t100000001\nf3\ti3\t100000003\nf4\ti4\t100000006\n"
        )
    elif precision_case == PrecisionCase.COVARIATE:
        (tmp_path / "covariates.tsv").write_text(
            "FID\tIID\tage\nf1\ti1\t100000001\nf2\ti2\t100000002\nf3\ti3\t100000003\nf4\ti4\t100000004\n"
        )
    elif precision_case == PrecisionCase.PREDICTION:
        # Fit the standardized residuals on chromosome 22 except for a
        # 1e-8 perturbation of the first prediction, lost in float32.
        (tmp_path / "predictions.loco").write_text(
            "FID_IID f1_i1 f2_i2 f3_i3 f4_i4\n"
            "22 0.7071067711865475 -0.7071067811865475 -0.7071067811865475 0.7071067811865475\n"
            "23 0 0 0 0\n"
        )
    # The final uncompressed diploid record ends with four 8-bit probability
    # pairs. Make all four genotypes homozygous for the first allele.
    genotype_path = tmp_path / "input.bgen"
    original = genotype_path.read_bytes()
    homozygous_probabilities = bytes([255, 0]) * 4
    genotype_path.write_bytes(original[: -len(homozygous_probabilities)] + homozygous_probabilities)

    # The native runner configures JAX process-wide. Isolate the real backend
    # from unit tests that have already initialized a device.
    completed = subprocess.run(
        [sys.executable, "-c", "import g.cli\ng.cli.main()", *native_startup.native_arguments(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    runtime = typing.cast("dict[str, object]", native_fixture.read_manifest(tmp_path)["runtime"])
    assert runtime["device"] == device
    results = pq.read_table(native_fixture.native_run_directory(tmp_path) / "parts").sort_by([("CHROM", "ascending")])
    assert results["CHROM"].to_pylist() == ["22", "23"]
    assert results["CORRECTION_METHOD"].to_pylist() == ["score", "score"]
    assert results["CORRECTION_STATUS"].to_pylist() == ["success", "failed"]
    for column in ("BETA", "SE", "CHISQ", "LOG10P"):
        values = results[column].to_numpy()
        if column in ("CHISQ", "LOG10P"):
            assert values.dtype == np.float64
            assert values[0] != np.float64(np.float32(values[0]))
        else:
            assert values.dtype == np.float32
        assert np.isfinite(values[0])
        assert np.isnan(values[1])

    # With an intercept, either additive shift preserves the residual
    # (0.5, -0.5, -0.5, 0.5) and its null mean squared error is 0.5.
    dosage = np.asarray([2.0, 0.0, 1.0, 254.0 / 255.0])
    centered_age = np.asarray([-1.5, -0.5, 0.5, 1.5])
    residual = dosage - np.mean(dosage) - centered_age * (centered_age @ dosage) / (centered_age @ centered_age)
    covariance = residual @ np.asarray([0.5, -0.5, -0.5, 0.5])
    expected_chi_squared = covariance**2 / (residual @ residual) / 0.5
    if precision_case == PrecisionCase.PREDICTION:
        # Only sample 1 has a remaining residual. Its magnitude cancels
        # against the null variance with two residual degrees of freedom.
        expected_chi_squared = 2.0 * residual[0] ** 2 / (residual @ residual)
    np.testing.assert_allclose(results["CHISQ"].to_numpy()[0], expected_chi_squared, atol=2.0e-6, rtol=0.0)
