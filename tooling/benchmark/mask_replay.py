"""Replay one engineered QT mask counterexample observed with REGENIE 4.1 and 4.1.3."""

from __future__ import annotations

import argparse
import csv
import enum
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import polars as pl

import g._core
import tests.parity.harness as parity
import tests.test_qt_sample_masks as fixture
import tooling.common.g_regenie as native_cli
import tooling.workbench.preflight as preflight


class Sample(enum.StrEnum):
    """Ordered rosters in the one-marker construction."""

    Y1 = "Y1"
    Y2 = "Y2"
    INTERSECTION = "intersection"


class Analysis(enum.StrEnum):
    """Trait-level outputs from the six official and three native invocations."""

    SINGLE = "single"
    BATCH = "batch"
    KEEP = "keep"
    STRICT = "strict"
    NATIVE_SINGLE = "g-single"
    NATIVE_BATCH = "g-batch"


@dataclass(frozen=True)
class Mask:
    """Expected ordered FID and IID pairs and their native sample-set fingerprint."""

    identifiers: list[str]
    fingerprint: str


type Statistics = dict[str, float]
type Measurements = dict[Analysis, dict[Sample, Statistics]]
type Record = dict[str, object]

TRAITS = (Sample.Y1, Sample.Y2)
VARIANT = dict(zip(parity.VARIANT_KEY_COLUMNS, ("22", "100001", "toy01", "A", "G"), strict=True))
WORKFLOW = parity.load_golden_metadata().workflow_by_identifier("quantitative_single_bgen_loco")
LIMITS = {limit.baseline_column: limit.absolute_tolerance for limit in WORKFLOW.tolerances}
NOMINAL, GENOME = (-math.log10(threshold) for threshold in parity.SIGNIFICANCE_P_VALUE_THRESHOLDS)
EXTENSION = Path(g._core.__file__).resolve()


def prepare_inputs(directory: Path) -> dict[Sample, Mask]:
    """Generate the test fixture and pad its chromosome 22 predictions with zero rows."""
    fixture.write_inputs(directory)
    samples = preflight.read_sample_identifiers(directory / "input.sample", 240)
    identifiers = [f"{sample.family} {sample.individual}" for sample in samples]
    with (directory / "traits.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if [f"{row['FID']} {row['IID']}" for row in rows] != identifiers:
        raise ValueError("Phenotype and genotype sample order differ.")
    masks: dict[Sample, Mask] = {}
    for sample, start, stop in ((Sample.Y1, 0, 144), (Sample.Y2, 96, 240), (Sample.INTERSECTION, 96, 144)):
        traits = TRAITS if sample is Sample.INTERSECTION else (sample,)
        indices = [index for index, row in enumerate(rows) if all(row[trait] != "NA" for trait in traits)]
        selected = [identifiers[index] for index in indices]
        if sorted(selected) != [f"F{index:03} I{index:03}" for index in range(start, stop)]:
            raise ValueError(f"Unexpected {sample} mask.")
        masks[sample] = Mask(selected, preflight.fingerprint_sample_set(samples, indices))
    (directory / "intersection.keep").write_text("\n".join(masks[Sample.INTERSECTION].identifiers) + "\n")
    for trait in TRAITS:
        path = directory / f"{trait}.loco"
        header, prediction = path.read_text().splitlines()
        ordered = ["FID_IID", *(sample.loco_key() for sample in samples)]
        if header.split() != ordered or not prediction.startswith("22 "):
            raise ValueError(f"Unexpected {trait} LOCO layout.")
        lines = [prediction if number == 22 else str(number) + " 0" * len(samples) for number in range(1, 24)]
        path.write_text("\n".join([header, *lines]) + "\n")
        (directory / f"{trait}.list").write_text(f"{trait} {trait}.loco\n")
    (directory / "batch.list").write_text("".join(f"{trait} {trait}.loco\n" for trait in TRAITS))
    return masks


def validate_roster(path: Path, mask: Mask) -> None:
    """Check both identifiers and their order in the actual --write-samples output."""
    if [" ".join(row.split()) for row in path.read_text().splitlines()] != mask.identifiers:
        raise ValueError(f"Incorrect ordered sample roster in {path.name}.")


def validate_fingerprint(plan: Record, mask: Mask) -> None:
    """Check sample count and identity separately for each native phenotype."""
    if plan.get("sample_count") != len(mask.identifiers) or plan.get("sample_set_fingerprint") != mask.fingerprint:
        raise ValueError("Incorrect sample count or sample_set_fingerprint.")


def validate_result(frame: pl.DataFrame, mask: Mask, *, native: bool) -> Statistics:
    """Require exactly one valid additive test at the prespecified oriented key."""
    if frame.height != 1:
        raise ValueError("Expected exactly one result row.")
    row = frame.row(0, named=True)
    status = (
        {"CORRECTION_METHOD": "score", "CORRECTION_STATUS": "success"} if native else {"TEST": "ADD", "EXTRA": "NA"}
    )
    for name, expected in {**VARIANT, **status, "N": str(len(mask.identifiers))}.items():
        if str(row.get(name)) != expected:
            raise ValueError(f"Incorrect {name} in result row.")
    values: Statistics = {}
    for field in (*LIMITS, "INFO"):
        value = row.get(field)
        if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"Missing or nonfinite {field}.")
        values[field] = float(value)
    if (
        not 0 <= values["INFO"] <= 1
        or values["A1FREQ"] != 0.25
        or values["SE"] <= 0
        or min(values["CHISQ"], values["LOG10P"]) < 0
    ):
        raise ValueError("Unexpected frequency or invalid test statistic.")
    return values


def sign(value: float) -> int:
    """Distinguish zero from positive and negative estimates."""
    return int(value > 0) - int(value < 0)


def compare_results(reference: Statistics, observed: Statistics) -> dict[str, float | bool]:
    """Apply the existing exclusive QT limits and both strict decision thresholds."""
    differences = {f"abs_{field}": abs(reference[field] - observed[field]) for field in LIMITS}
    checks = {
        "within_limits": all(differences[f"abs_{field}"] < limit for field, limit in LIMITS.items()),
        "same_sign": sign(reference["BETA"]) == sign(observed["BETA"]),
        "same_nominal": (reference["LOG10P"] > NOMINAL) == (observed["LOG10P"] > NOMINAL),
        "same_genome": (reference["LOG10P"] > GENOME) == (observed["LOG10P"] > GENOME),
    }
    return {**differences, **checks, "passed": all(checks.values())}


def run_command(directory: Path, name: str, arguments: list[str], commands: list[Record]) -> None:
    """Preserve the exact argument vector, console and exit status of each process."""
    console = directory / f"{name}.console"
    entry: Record = {"argv": arguments, "log": console.name, "return_code": None}
    commands.append(entry)
    try:
        with console.open("xb") as stream:
            process = subprocess.run(arguments, cwd=directory, stdout=stream, stderr=subprocess.STDOUT, check=False)
        entry["return_code"] = process.returncode
        if process.returncode:
            raise ValueError(f"{name} exited {process.returncode}. See {console}.")
    finally:
        (directory / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")


def official_results(
    directory: Path, executable: Path, masks: dict[Sample, Mask], commands: list[Record], summary: Record
) -> Measurements:
    """Contrast ordinary joint scores and strict intersection scores with their own singles."""
    results: Measurements = {}
    for analysis in (Analysis.SINGLE, Analysis.BATCH, Analysis.KEEP, Analysis.STRICT):
        restricted = analysis in (Analysis.STRICT, Analysis.KEEP)
        options = ["--strict"] if analysis is Analysis.STRICT else []
        if analysis is Analysis.KEEP:
            options = ["--keep", "intersection.keep"]
        results[analysis] = {}
        for traits in [TRAITS] if analysis in (Analysis.BATCH, Analysis.STRICT) else [(trait,) for trait in TRAITS]:
            name = str(analysis) if len(traits) == 2 else f"{analysis}-{traits[0]}"
            predictions = "batch.list" if len(traits) == 2 else f"{traits[0]}.list"
            arguments = [
                str(executable),
                "--step",
                "2",
                "--bgen",
                "input.bgen",
                "--sample",
                "input.sample",
                "--ref-first",
                "--phenoFile",
                "traits.tsv",
                "--phenoColList",
                ",".join(traits),
                "--covarFile",
                "covariates.tsv",
                "--covarColList",
                "balance",
                "--pred",
                predictions,
                "--threads",
                "1",
                "--qt",
                "--bsize",
                "1",
                "--minMAC",
                "5",
                "--write-samples",
                *options,
                "--out",
                name,
            ]
            run_command(directory, name, arguments, commands)
            log = (directory / f"{name}.log").read_text()
            analyzed = 48 if restricted else (240 if len(traits) == 2 else 144)
            banner = re.search(r"\bREGENIE v([^\s|]+)", log)
            if not banner:
                raise ValueError(f"Missing REGENIE version in {name}.log.")
            version = banner[1].removesuffix(".gz")
            if summary["regenie_version"] not in (None, version):
                raise ValueError("Inconsistent REGENIE versions.")
            summary["regenie_version"] = version
            if ("--strict" in log) != (analysis is Analysis.STRICT) or ("--keep intersection.keep" in log) != (
                analysis is Analysis.KEEP
            ):
                raise ValueError(f"Wrong sample selection flags for {name}.")
            if not re.search(rf"number of individuals used in analysis\s*=\s*{analyzed}\b", log):
                raise ValueError(f"Wrong analysis size for {name}.")
            if set(directory.glob(f"{name}_*.regenie")) != {directory / f"{name}_{trait}.regenie" for trait in traits}:
                raise ValueError(f"Wrong phenotype outputs for {name}.")
            for trait in traits:
                mask = masks[Sample.INTERSECTION if restricted else trait]
                if f"-file [{trait}.loco] for phenotype '{trait}'" not in log:
                    raise ValueError(f"Missing {trait} prediction in {name}.log.")
                table = directory / f"{name}_{trait}.regenie"
                validate_roster(table.with_suffix(".regenie.ids"), mask)
                frame = pl.read_csv(table, separator=" ", schema_overrides=parity.REGENIE_SCHEMA_OVERRIDES)
                results[analysis][trait] = validate_result(frame, mask, native=False)
    return results


NATIVE_ENTRY = """import sys, pathlib, g._core, g.cli
if pathlib.Path(g._core.__file__).resolve() != pathlib.Path(sys.argv.pop(1)):
    raise SystemExit("Native extension changed")
g.cli.main()
"""


def native_results(
    directory: Path, device: native_cli.RegenieDevice, masks: dict[Sample, Mask], commands: list[Record]
) -> Measurements:
    """Run isolated native singles and a two-phenotype batch through the same interpreter."""
    results: Measurements = {Analysis.NATIVE_SINGLE: {}, Analysis.NATIVE_BATCH: {}}
    for traits in [(Sample.Y1,), (Sample.Y2,), TRAITS]:
        joint = len(traits) == 2
        analysis = Analysis.NATIVE_BATCH if joint else Analysis.NATIVE_SINGLE
        name = str(analysis) if joint else f"{analysis}-{traits[0]}"
        predictions = Path("batch.list" if joint else f"{traits[0]}.list")
        specification = native_cli.RegenieRunSpec(
            trait_kind=native_cli.RegenieTraitKind.QUANTITATIVE,
            command_prefix=(sys.executable, "-c", NATIVE_ENTRY, str(EXTENSION), "batch" if joint else "regenie"),
            inputs=native_cli.RegenieInputSpec(
                Path("input.bgen"),
                Path("input.sample"),
                Path("traits.tsv"),
                traits,
                Path("covariates.tsv"),
                ("balance",),
                predictions,
                Path(name),
            ),
            compute=native_cli.RegenieComputeOptions(
                device=device,
                bsize=1,
                cpu_threads=1,
                multi_phenotype_sample_mode=native_cli.RegenieMultiPhenotypeSampleMode.PER_PHENOTYPE,
                jax_cache_dir=Path("jax-cache"),
            ),
            output=native_cli.RegenieOutputOptions(output_run_directory=Path(name), writer_threads=1),
            diagnostics=native_cli.RegenieDiagnosticsOptions(native_cli.RegenieTelemetry.OFF),
            binary=None,
        )
        configuration = native_cli.write_regenie_toml(specification, directory / f"{name}.toml")
        run_command(directory, name, native_cli.render_g_regenie_command(specification, configuration), commands)
        folders = sorted((directory / name).glob("*.run"))
        for trait, folder in zip(traits, folders, strict=True):
            manifest = json.loads((folder / "run_manifest.json").read_text())
            if manifest["status"] != "completed" or manifest["runtime"]["device"] != device:
                raise ValueError(f"Wrong status or device for {folder.name}.")
            plan = manifest["execution_plan"]
            validate_fingerprint(plan, masks[trait])
            if (
                plan["association_mode"] != "regenie2_linear"
                or plan["variant_count"] != 1
                or plan["jax_policy"]["enable_x64"] is not True
            ):
                raise ValueError(f"Wrong native QT plan for {folder.name}.")
            if plan["phenotype_name"] != trait or plan["multi_phenotype_sample_mode"] != "per-phenotype":
                raise ValueError(f"Wrong phenotype or mask mode for {folder.name}.")
            (prediction,) = plan["prediction_inputs"]["loco_files"]
            if prediction["phenotype"] != trait or prediction["content_sha256"] != parity.sha256_file(
                directory / f"{trait}.loco"
            ):
                raise ValueError(f"Incorrect LOCO input for {folder.name}.")
            (part,) = (folder / "parts").glob("*.parquet")
            checksum = parity.sha256_file(part)
            if (
                manifest["part_sha256"] != {part.name: checksum}
                or part.with_name(f".{part.name}.sha256").read_text().strip() != checksum
            ):
                raise ValueError(f"Incorrect checksum for {part}.")
            results[analysis][trait] = validate_result(pl.read_parquet(part), masks[trait], native=True)
    return results


def report(directory: Path, results: Measurements, masks: dict[Sample, Mask]) -> None:
    """Retain all observed agreements separately from the expected joint Y1 decision change."""
    rows: list[Record] = []
    checks: list[Record] = []
    for analysis, values in results.items():
        for trait, statistics in values.items():
            mask = masks[Sample.INTERSECTION if analysis in (Analysis.KEEP, Analysis.STRICT) else trait]
            score = statistics["LOG10P"]
            rows.append(
                {
                    "analysis": analysis,
                    "trait": trait,
                    **VARIANT,
                    "N": len(mask.identifiers),
                    "sample_set_fingerprint": mask.fingerprint,
                    **statistics,
                    "sign": sign(statistics["BETA"]),
                    "nominal": score > NOMINAL,
                    "genome": score > GENOME,
                    "near_threshold": any(
                        abs(score - boundary) <= parity.SCORE_LOG10P_ROUNDING_RADIUS for boundary in (NOMINAL, GENOME)
                    ),
                }
            )
    for analysis, baseline in (
        (Analysis.BATCH, Analysis.SINGLE),
        (Analysis.STRICT, Analysis.KEEP),
        (Analysis.NATIVE_SINGLE, Analysis.SINGLE),
        (Analysis.NATIVE_BATCH, Analysis.SINGLE),
        (Analysis.NATIVE_BATCH, Analysis.NATIVE_SINGLE),
    ):
        for trait in TRAITS:
            reference = results[baseline][trait]
            observed = results[analysis][trait]
            comparison = compare_results(reference, observed)
            if analysis is Analysis.BATCH:
                # The mixed-mask contrast is a diagnostic. Keep its actual failed agreement visible.
                nominal = (
                    reference["LOG10P"] > NOMINAL >= observed["LOG10P"]
                    if trait is Sample.Y1
                    else comparison["same_nominal"]
                )
                expected = (
                    nominal
                    and comparison["same_genome"]
                    and comparison["same_sign"]
                    and not comparison["within_limits"]
                )
            else:
                expected = comparison["passed"] and (baseline is not Analysis.NATIVE_SINGLE or reference == observed)
            checks.append(
                {
                    "analysis": analysis,
                    "reference": baseline,
                    "trait": trait,
                    **comparison,
                    "equal_statistics": reference == observed,
                    "expected_result": expected,
                }
            )
    for filename, records in (("results.tsv", rows), ("checks.tsv", checks)):
        with (directory / filename).open("x") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    if any(row["near_threshold"] for row in rows) or not all(check["expected_result"] for check in checks):
        raise ValueError("Unexpected result or ambiguous threshold. See results.tsv and checks.tsv.")


def main() -> int:
    """Run the fixed, post hoc example once in a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenie", type=Path, required=True, help="Official REGENIE executable")
    parser.add_argument("--out", type=Path, required=True, help="New directory for synthetic inputs and reports")
    parser.add_argument("--device", choices=list(native_cli.RegenieDevice), default=native_cli.RegenieDevice.CPU)
    arguments = parser.parse_args()
    directory = Path(arguments.out).absolute()
    try:
        directory.mkdir(mode=0o700, parents=True)
    except OSError as error:
        parser.error(str(error))
    device = native_cli.RegenieDevice(arguments.device)
    summary: Record = {"status": "failed", "device": device, "regenie_version": None, "limits": LIMITS, "error": None}
    commands: list[Record] = []
    try:
        executable = Path(arguments.regenie).resolve(strict=True)
        summary.update(
            regenie_sha256=parity.sha256_file(executable),
            extension=str(EXTENSION),
            extension_sha256=parity.sha256_file(EXTENSION),
        )
        masks = prepare_inputs(directory)
        hashes = {path.name: parity.sha256_file(path) for path in sorted(directory.iterdir())}
        summary["inputs"] = hashes
        summary["sample_counts"] = {sample: len(mask.identifiers) for sample, mask in masks.items()}
        results = official_results(directory, executable, masks, commands, summary)
        results.update(native_results(directory, device, masks, commands))
        report(directory, results, masks)
        if any(parity.sha256_file(directory / name) != checksum for name, checksum in hashes.items()):
            raise ValueError("A shared input file changed during execution.")
        if summary["regenie_sha256"] != parity.sha256_file(executable) or summary[
            "extension_sha256"
        ] != parity.sha256_file(EXTENSION):
            raise ValueError("An executable changed during execution.")
        summary["status"] = "passed"
    except (OSError, ValueError, KeyError, TypeError, pl.exceptions.PolarsError) as error:
        summary["error"] = str(error)
        print(f"Replay failed. {error}", file=sys.stderr)
        return 1
    finally:
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Reproduced the engineered Y1 decision change in REGENIE {summary['regenie_version']}. "
        f"See {directory / 'checks.tsv'}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
