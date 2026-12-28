"""Build upstream REGENIE Step 2 commands for the baseline and paper benchmarks."""

from __future__ import annotations

import enum
import typing

if typing.TYPE_CHECKING:
    from pathlib import Path


class AssociationMode(enum.StrEnum):
    """Single-variant Step 2 models covered by the paper."""

    QUANTITATIVE = "qt"
    BINARY_SCORE = "bt_score"
    BINARY_FIRTH = "bt_firth"


def build_command(
    executable: str,
    *,
    mode: AssociationMode,
    bgen: Path,
    sample: Path,
    phenotype: Path,
    covariates: Path,
    predictions: Path,
    output: Path,
    block_size: int = 400,
    phenotype_column: str | None = None,
    covariate_columns: tuple[str, ...] = (),
    threads: int | None = None,
    minimum_minor_allele_count: float | None = None,
    firth_threshold: float | None = None,
) -> list[str]:
    """Render the official additive test with ref-first BGEN and 1/2 binary coding."""
    command = [
        executable,
        "--step",
        "2",
        "--bgen",
        str(bgen),
        "--sample",
        str(sample),
        "--ref-first",
        "--phenoFile",
        str(phenotype),
        "--covarFile",
        str(covariates),
    ]
    if phenotype_column is not None:
        command.extend(["--phenoCol", phenotype_column])
    if covariate_columns:
        command.extend(["--covarColList", ",".join(covariate_columns)])
    command.extend(["--qt"] if mode == AssociationMode.QUANTITATIVE else ["--bt", "--cc12"])
    if mode == AssociationMode.BINARY_FIRTH:
        command.extend(["--firth", "--approx"])
        if firth_threshold is not None:
            command.extend(["--pThresh", str(firth_threshold)])
    if threads is not None:
        command.extend(["--threads", str(threads)])
    if minimum_minor_allele_count is not None:
        command.extend(["--minMAC", str(minimum_minor_allele_count)])
    return [*command, "--bsize", str(block_size), "--pred", str(predictions), "--out", str(output)]
