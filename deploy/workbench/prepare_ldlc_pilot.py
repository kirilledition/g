"""Prepare the CDRv9 LDL-C technical pilot tables inside the Controlled Tier workspace."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np
import polars as pl

PRINCIPAL_COMPONENTS = ["PC1", "PC2", "PC3", "PC4", "PC5"]
IDENTIFIERS = ["FID", "IID"]
PILOT_SEED = 20261201


def prepare_tables(measurements: Path, eligible_samples: Path, output: Path, sample_count: int) -> None:
    """Intersect reviewed genetic eligibility with one LDL-C record per person and write pilot tables."""
    if sample_count < 10:
        raise ValueError("The LDL-C pilot requires at least ten complete participants.")
    phenotype = pl.read_csv(measurements, schema_overrides={"person_id": pl.String}).select(
        "person_id", "ldl_adjusted_mg_dl", "age_at_ldl", "sex_binary"
    )
    genetics = pl.read_csv(
        eligible_samples, separator="\t", schema_overrides=dict.fromkeys(["person_id", *IDENTIFIERS], pl.String)
    ).select("person_id", *IDENTIFIERS, *PRINCIPAL_COMPONENTS)
    if genetics.select(IDENTIFIERS).is_duplicated().any():
        raise ValueError("Duplicate genotype FID/IID in eligibility input.")
    for table, names in ((genetics, ["person_id", *IDENTIFIERS]), (phenotype, ["person_id"])):
        if table.filter(pl.any_horizontal(pl.col(names).is_null() | pl.col(names).str.contains(r"\s|^$"))).height:
            raise ValueError("Identifiers must be nonempty and contain no whitespace.")
    eligible = genetics.join(phenotype, on="person_id", how="inner", validate="1:1").sort("person_id")
    numeric_columns = ["ldl_adjusted_mg_dl", "age_at_ldl", "sex_binary", *PRINCIPAL_COMPONENTS]
    eligible = eligible.with_columns(pl.col(numeric_columns).cast(pl.Float64))
    eligible = eligible.filter(
        pl.all_horizontal(pl.col(numeric_columns).is_finite())
        & (pl.col("ldl_adjusted_mg_dl") > 0)
        & (pl.col("age_at_ldl") >= 18)
        & pl.col("sex_binary").is_in([0, 1])
    )
    if eligible.height < sample_count:
        raise ValueError(f"Only {eligible.height} complete participants available for requested {sample_count}.")
    cohort = eligible.sample(n=sample_count, shuffle=True, seed=PILOT_SEED).sort("FID", "IID")
    design = np.column_stack((np.ones(cohort.height), cohort.select("age_at_ldl", "sex_binary").to_numpy()))
    values = cohort.get_column("ldl_adjusted_mg_dl").to_numpy()
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Age/sex regression design is rank deficient.")
    residuals = values - design @ coefficients
    # Backward-error scale for the fit and subtraction, including cancellation in X @ beta.
    response_scale = np.max(np.abs(values) + np.abs(design) @ np.abs(coefficients))
    fit_tolerance = np.finfo(values.dtype).eps * max(design.shape) * response_scale
    if np.ptp(residuals) <= 2 * fit_tolerance:
        raise ValueError("LDL-C has no residual variation above numerical precision after age/sex adjustment.")
    ranks = pl.Series("residual", residuals).rank(method="average").to_list()
    normal = statistics.NormalDist()
    normalized = [normal.inv_cdf((rank_value - 0.5) / cohort.height) for rank_value in ranks]
    output.mkdir(mode=0o700, exist_ok=False)
    cohort.select(IDENTIFIERS).write_csv(output / "keep.tsv", separator="\t")
    cohort.select(*IDENTIFIERS, *PRINCIPAL_COMPONENTS).write_csv(output / "covariates.tsv", separator="\t")
    cohort.select(IDENTIFIERS).with_columns(pl.Series("LDLC", normalized)).write_csv(
        output / "phenotypes.tsv", separator="\t"
    )


def main() -> None:
    """Prepare a deterministic sample after genomic eligibility and phenotype availability checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--eligible-samples", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sample-count", default=2000, type=int)
    arguments = parser.parse_args()
    prepare_tables(arguments.measurements, arguments.eligible_samples, arguments.out, arguments.sample_count)


if __name__ == "__main__":
    main()
