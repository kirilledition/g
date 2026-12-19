"""Validate LDL-C table preparation with invented participants."""

from __future__ import annotations

import typing

import polars as pl
import pytest

from deploy.workbench import prepare_ldlc_pilot

if typing.TYPE_CHECKING:
    from pathlib import Path


def write_inputs(directory: Path, *, variation: pl.Expr, shuffle: bool) -> None:
    """Write independent clinical and genomic input tables in reproducibly permuted order."""
    rows = pl.DataFrame({"index": list(range(55))}).with_columns(
        pl.col("index").cast(pl.String).str.pad_start(4, "0").alias("person_id"),
        (18.5 + pl.col("index") % 45).alias("age_at_ldl"),
        (pl.col("index") % 2).alias("sex_binary"),
    )
    clinical = rows.filter(pl.col("index") != 1).with_columns(variation.alias("ldl_adjusted_mg_dl"))
    genetic = rows.filter(pl.col("index") != 2).with_columns(
        pl.lit("0").alias("FID"),
        pl.col("person_id").alias("IID"),
        *[(pl.col("index") / divisor).alias(f"PC{divisor}") for divisor in range(1, 6)],
    )
    if shuffle:
        clinical = clinical.sample(fraction=1, shuffle=True, seed=17)
        genetic = genetic.sample(fraction=1, shuffle=True, seed=41)
    clinical.select("person_id", "ldl_adjusted_mg_dl", "age_at_ldl", "sex_binary").write_csv(directory / "ldlc.csv")
    genetic.select("person_id", "FID", "IID", *prepare_ldlc_pilot.PRINCIPAL_COMPONENTS).write_csv(
        directory / "eligible.tsv", separator="\t"
    )


EXPLAINED_LDLC = 62 + 1.25 * pl.col("age_at_ldl") + 3.5 * pl.col("sex_binary")


@pytest.mark.parametrize("values", [pl.lit(114.5), EXPLAINED_LDLC], ids=["constant", "age-and-sex"])
def test_reject_uninformative_residuals(tmp_path: Path, values: pl.Expr) -> None:
    """An exact fit may produce distinct roundoff-sized residuals which must never be ranked."""
    write_inputs(tmp_path, variation=values, shuffle=False)
    destination = tmp_path / "result"
    with pytest.raises(ValueError, match="no residual variation"):
        prepare_ldlc_pilot.prepare_tables(tmp_path / "ldlc.csv", tmp_path / "eligible.tsv", destination, 36)
    assert not destination.exists()


def test_stable_analysis_under_input_reordering(tmp_path: Path) -> None:
    """Cohort, transformed phenotype and covariates survive independent source-row permutations."""
    values = EXPLAINED_LDLC + (pl.col("index") ** 2 % 19)
    for shuffle, name in ((False, "original"), (True, "permuted")):
        write_inputs(tmp_path, variation=values, shuffle=shuffle)
        prepare_ldlc_pilot.prepare_tables(tmp_path / "ldlc.csv", tmp_path / "eligible.tsv", tmp_path / name, 36)
    for name in ("keep.tsv", "phenotypes.tsv", "covariates.tsv"):
        original = (tmp_path / "original" / name).read_bytes()
        assert len(original.splitlines()) == 37
        assert original == (tmp_path / "permuted" / name).read_bytes()
