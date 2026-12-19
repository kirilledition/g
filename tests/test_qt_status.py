"""Quantitative score diagnostics across the real JAX, native and Parquet path."""

from __future__ import annotations

import subprocess
import sys
import typing

import numpy as np
import pyarrow.parquet as pq

import tests.test_native_cli_interruptions as native_fixture
import tests.test_native_cli_resume_startup as native_startup

if typing.TYPE_CHECKING:
    from pathlib import Path


def test_quantitative_score_status_reaches_parquet(tmp_path: Path) -> None:
    """Keep a valid variant and a monomorphic variant distinguishable on disk."""
    native_fixture.write_native_inputs(tmp_path)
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
    results = pq.read_table(native_fixture.native_run_directory(tmp_path) / "parts").sort_by([("CHROM", "ascending")])
    assert results["CHROM"].to_pylist() == ["22", "23"]
    assert results["CORRECTION_METHOD"].to_pylist() == ["score", "score"]
    assert results["CORRECTION_STATUS"].to_pylist() == ["success", "failed"]
    for column in ("BETA", "SE", "CHISQ", "LOG10P"):
        values = results[column].to_numpy()
        assert np.isfinite(values[0])
        assert np.isnan(values[1])

    # With age 1..4 and an intercept, the phenotype residual is
    # (0.5, -0.5, -0.5, 0.5) and its null mean squared error is 0.5.
    dosage = np.asarray([2.0, 0.0, 1.0, 254.0 / 255.0])
    centered_age = np.asarray([-1.5, -0.5, 0.5, 1.5])
    residual = dosage - np.mean(dosage) - centered_age * (centered_age @ dosage) / (centered_age @ centered_age)
    covariance = residual @ np.asarray([0.5, -0.5, -0.5, 0.5])
    expected_chi_squared = covariance**2 / (residual @ residual) / 0.5
    np.testing.assert_allclose(results["CHISQ"].to_numpy()[0], expected_chi_squared, atol=2.0e-6, rtol=0.0)
