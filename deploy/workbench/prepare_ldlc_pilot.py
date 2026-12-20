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


def read_measurements(measurements: Path) -> pl.DataFrame:
    """Read the continuous age and validate the calendar decision from newer exports."""
    table = pl.read_csv(measurements, schema_overrides={"person_id": pl.String, "adult_at_ldl": pl.String})
    columns = ["person_id", "ldl_adjusted_mg_dl", "age_at_ldl", "sex_binary"]
    # Polars automatically renames duplicate CSV headers.
    for name in table.columns:
        if name.startswith("adult_at_ldl_duplicated_") or (
            name.strip().lower() == "adult_at_ldl" and name != "adult_at_ldl"
        ):
            raise ValueError("Expected a single adult_at_ldl column with the exact SQL header.")
    if "adult_at_ldl" not in table.columns:
        return table.select(columns)
    flags = table.get_column("adult_at_ldl").str.to_lowercase()
    if flags.null_count() or not flags.is_in(["true", "false"]).all():
        raise ValueError("Every adult_at_ldl flag must be TRUE or FALSE.")
    return table.select(*columns, (flags == "true").alias("adult_at_ldl"))


def prepare_tables(
    measurements: Path, eligible_samples: Path, output: Path, sample_count: int, *, exclusions: Path | None = None
) -> None:
    """Select participants before fitting and ranking their LDL-C residuals.

    Args:
        measurements: One LDL-C record per person.
        eligible_samples: Reviewed genetic eligibility, canonical IDs and principal components.
        output: New directory for the three pilot tables.
        sample_count: Required number of complete participants after exclusions.
        exclusions: Optional canonical FID/IID list shared with genotype preparation.

    """
    if sample_count < 10:
        raise ValueError("The LDL-C pilot requires at least ten complete participants.")
    phenotype = read_measurements(measurements)
    genetics = pl.read_csv(
        eligible_samples, separator="\t", schema_overrides=dict.fromkeys(["person_id", *IDENTIFIERS], pl.String)
    ).select("person_id", *IDENTIFIERS, *PRINCIPAL_COMPONENTS)
    if genetics.select(IDENTIFIERS).is_duplicated().any():
        raise ValueError("Duplicate genotype FID/IID in eligibility input.")
    for table, names in ((genetics, ["person_id", *IDENTIFIERS]), (phenotype, ["person_id"])):
        if table.filter(pl.any_horizontal(pl.col(names).is_null() | pl.col(names).str.contains(r"\s|^$"))).height:
            raise ValueError("Identifiers must be nonempty and contain no whitespace.")
    eligible = genetics.join(phenotype, on="person_id", how="inner", validate="1:1")
    if exclusions is not None:
        # Keep the original standalone invocation usable without the project tooling on sys.path.
        from tooling.data import all_of_us_inputs

        excluded = all_of_us_inputs.read_cohort_list(exclusions)
        if excluded:
            excluded_pairs = pl.DataFrame(
                [(identity.family_id, identity.individual_id) for identity in excluded],
                schema=IDENTIFIERS,
                orient="row",
            )
            eligible = eligible.join(excluded_pairs, on=IDENTIFIERS, how="anti")
    eligible = eligible.sort("person_id")
    numeric_columns = ["ldl_adjusted_mg_dl", "age_at_ldl", "sex_binary", *PRINCIPAL_COMPONENTS]
    eligible = eligible.with_columns(pl.col(numeric_columns).cast(pl.Float64))
    adult = pl.col("adult_at_ldl") if "adult_at_ldl" in eligible.columns else pl.col("age_at_ldl") >= 18
    eligible = eligible.filter(
        pl.all_horizontal(pl.col(numeric_columns).is_finite())
        & (pl.col("ldl_adjusted_mg_dl") > 0)
        & adult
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
    parser.add_argument(
        "--exclusions", type=Path, help="Canonical FID/IID exclusion TSV used for genotype preparation."
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sample-count", default=2000, type=int)
    arguments = parser.parse_args()
    prepare_tables(
        arguments.measurements,
        arguments.eligible_samples,
        arguments.out,
        arguments.sample_count,
        exclusions=arguments.exclusions,
    )


if __name__ == "__main__":
    main()
