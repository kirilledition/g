"""Run and audit three matched Step 2 models against the official REGENIE executable."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import enum
import importlib.metadata
import importlib.util
import json
import platform
import shlex
import shutil
import subprocess
import sys
import time
import typing
from pathlib import Path

from tooling.benchmark import regenie_step2
from tooling.common import g_regenie
from tooling.workbench import manifest, preflight, profile, storage

BLOCK_SIZE = 400
FIRTH_THRESHOLD = 0.05
MINIMUM_MINOR_ALLELE_COUNT = 0.5
REPOSITORY = Path(__file__).resolve().parents[2]


class Implementation(enum.StrEnum):
    """Processes compared on each set of scientific inputs."""

    UPSTREAM = "regenie_cpu"
    CPU = "g_cpu"
    GPU = "g_gpu"


class Status(enum.StrEnum):
    """Execution or numerical comparison outcome."""

    PASSED = "passed"
    FAILED = "failed"
    NOT_RUN = "not_run"


@dataclasses.dataclass
class Cell:
    """Command, execution evidence, and independent comparison state for one cell."""

    mode: regenie_step2.AssociationMode
    implementation: Implementation
    command: list[str]
    output_root: Path
    status: Status = Status.NOT_RUN
    reason: str = ""
    seconds: float | None = None
    return_code: int | None = None
    variant_rows: int | None = None
    comparison: dict[str, object] = dataclasses.field(default_factory=lambda: {"status": Status.NOT_RUN})


def read_spec(
    document: dict[str, manifest.JsonValue], directory: Path, mode: regenie_step2.AssociationMode, output: Path
) -> g_regenie.RegenieInputSpec:
    """Resolve one phenotype's input files independently of the current working directory."""
    prefix = "qt" if mode == regenie_step2.AssociationMode.QUANTITATIVE else "bt"

    def path(key: str) -> Path:
        return (directory / manifest.text(document.get(key), key)).resolve()

    column = manifest.safe_name(document.get(f"{prefix}_column"), f"{prefix}_column")
    return g_regenie.RegenieInputSpec(
        bgen_path=path("bgen"),
        sample_path=path("sample"),
        phenotype_path=path(f"{prefix}_phenotypes"),
        phenotype_columns=(column,),
        covariate_path=path("covariates"),
        covariate_columns=manifest.names(document.get("covariate_columns"), "covariate_columns", allow_empty=False),
        prediction_list_path=path(f"{prefix}_predictions"),
        output_prefix=output,
    )


def validate_inputs(
    spec: g_regenie.RegenieInputSpec,
    *,
    binary: bool,
    expected: int,
    chromosomes: set[str],
    digests: dict[str, str],
) -> dict[str, int]:
    """Check the cohort, coding, upstream LOCO IDs and variant count before either engine runs."""
    if spec.covariate_path is None:
        raise ValueError("A covariate table is required.")
    header = profile.read_header(spec.bgen_path)
    if header.variant_count != expected:
        raise ValueError(f"Manifest declares {expected} variants; BGEN declares {header.variant_count}.")
    samples = preflight.read_sample_identifiers(spec.sample_path, header.sample_count)
    traits = preflight.read_selected_table(spec.phenotype_path, spec.phenotype_columns, binary=binary)
    covariates = preflight.read_selected_table(spec.covariate_path, spec.covariate_columns, binary=False)
    selected = {
        sample
        for sample in samples
        if sample in traits
        and traits[sample][0] is not None
        and sample in covariates
        and None not in covariates[sample]
    }
    if len(selected) <= len(spec.covariate_columns) + 2:
        raise ValueError("Too few complete samples in the selected phenotype/covariate intersection.")
    rows = [line.split() for line in spec.prediction_list_path.read_text().splitlines() if line.strip()]
    if len(rows) != 1 or len(rows[0]) != 2 or rows[0][0] != spec.phenotype_columns[0]:
        raise ValueError("Use a one-phenotype prediction list matching the selected column.")
    prediction = Path(rows[0][1])
    if not prediction.is_absolute():
        raise ValueError("Use absolute LOCO paths in the prediction list for both executables.")
    if not chromosomes.issubset(preflight.validate_loco(prediction, selected)):
        raise ValueError("LOCO file lacks predictions for a declared test chromosome.")
    for source in (
        spec.bgen_path,
        spec.sample_path,
        spec.phenotype_path,
        spec.covariate_path,
        spec.prediction_list_path,
        prediction,
    ):
        if str(source) not in digests:
            digests[str(source)] = storage.file_digest(source).sha256
    counts = {"source_samples": header.sample_count, "analysis_samples": len(selected)}
    if binary:
        cases = sum(traits[sample][0] == 2.0 for sample in selected)
        if cases in {0, len(selected)}:
            raise ValueError("The complete-case binary sample must contain cases and controls.")
        counts.update(cases=cases, controls=len(selected) - cases)
    return counts


def build_cell(
    mode: regenie_step2.AssociationMode,
    implementation: Implementation,
    inputs: g_regenie.RegenieInputSpec,
    *,
    directory: Path,
    regenie: str,
    native: str,
    threads: int,
) -> Cell:
    """Generate the upstream command or a matching native command and explicit TOML."""
    directory.mkdir(parents=True)
    prefix = directory / "association"
    inputs = dataclasses.replace(inputs, output_prefix=prefix)
    is_binary = mode != regenie_step2.AssociationMode.QUANTITATIVE
    if implementation == Implementation.UPSTREAM:
        if inputs.covariate_path is None:
            raise ValueError("A covariate table is required.")
        command = regenie_step2.build_command(
            regenie,
            mode=mode,
            bgen=inputs.bgen_path,
            sample=inputs.sample_path,
            phenotype=inputs.phenotype_path,
            phenotype_column=inputs.phenotype_columns[0],
            covariates=inputs.covariate_path,
            covariate_columns=inputs.covariate_columns,
            predictions=inputs.prediction_list_path,
            output=prefix,
            block_size=BLOCK_SIZE,
            threads=threads,
            minimum_minor_allele_count=MINIMUM_MINOR_ALLELE_COUNT,
            firth_threshold=FIRTH_THRESHOLD,
        )
    else:
        firth = mode == regenie_step2.AssociationMode.BINARY_FIRTH
        binary_options = (
            g_regenie.RegenieBinaryOptions(
                g_regenie.RegenieBinaryFallback.FIRTH_APPROXIMATE
                if firth
                else g_regenie.RegenieBinaryFallback.SCORE_ONLY,
                p_threshold=FIRTH_THRESHOLD if firth else None,
                firth_se=False,
            )
            if is_binary
            else None
        )
        device = g_regenie.RegenieDevice.CPU if implementation == Implementation.CPU else g_regenie.RegenieDevice.GPU
        spec = g_regenie.RegenieRunSpec(
            g_regenie.RegenieTraitKind.BINARY if is_binary else g_regenie.RegenieTraitKind.QUANTITATIVE,
            (native, "regenie"),
            inputs,
            g_regenie.RegenieComputeOptions(
                device,
                BLOCK_SIZE,
                cpu_threads=threads,
                jax_cache_dir=directory / "jax-cache",
            ),
            g_regenie.RegenieOutputOptions(output_run_directory=prefix, writer_threads=1),
            g_regenie.RegenieDiagnosticsOptions(),
            binary_options,
        )
        config = g_regenie.write_regenie_toml(spec, directory / "settings.toml")
        command = g_regenie.render_g_regenie_command(spec, config)
    return Cell(mode, implementation, command, prefix)


def run_cell(cell: Cell) -> None:
    """Measure wall time through process exit and preserve both streams even on failure."""
    if shutil.which(cell.command[0]) is None:
        cell.reason = f"Executable unavailable: {cell.command[0]}"
        return
    console = cell.output_root.parent / "console.log"
    with console.open("wb") as output:
        start = time.perf_counter()
        try:
            result = subprocess.run(cell.command, stdout=output, stderr=subprocess.STDOUT, check=False)
        except OSError as error:
            cell.status, cell.reason = Status.FAILED, str(error)
            return
        cell.seconds = time.perf_counter() - start
    cell.return_code = result.returncode
    if result.returncode:
        cell.status, cell.reason = Status.FAILED, f"Process exited {result.returncode}; see {console}."
    else:
        cell.status = Status.PASSED


def capture(arguments: list[str]) -> str | None:
    """Read a short optional system or version query without requiring its executable."""
    try:
        result = subprocess.run(arguments, check=False, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as _error:
        return None
    return (result.stdout + result.stderr).strip() if result.returncode == 0 else None


def package_version(name: str) -> str | None:
    """Read a version without loading the native runtime into the measuring process."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment(regenie: str, native: str) -> dict[str, object]:
    """Identify the exact upstream binary, active native build, revision and hardware."""
    resolved = shutil.which(regenie)
    native_library = None
    if package_version("g") is not None:
        package = importlib.util.find_spec("g")
        for location in (package.submodule_search_locations if package else None) or []:
            extension = next(Path(location).glob("_core*.so"), None)
            if extension is not None:
                native_library = storage.file_digest(extension).sha256
                break
    return {
        "source_sha": capture(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"]),
        "tracked_changes": capture(["git", "-C", str(REPOSITORY), "status", "--porcelain", "--untracked-files=no"]),
        "g": {"executable": native, "version": package_version("g"), "native_extension_sha256": native_library},
        "regenie": {
            "executable": resolved,
            "version": capture([regenie, "--version"]),
            "executable_sha256": storage.file_digest(Path(resolved)).sha256 if resolved else None,
        },
        "python": sys.version,
        "jax": package_version("jax"),
        "jaxlib": package_version("jaxlib"),
        "platform": platform.platform(),
        "cpu": capture(["lscpu"]) or capture(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine(),
        "gpu_and_driver": capture(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
        ),
    }


def inspect_output(cell: Cell, trait: str, expected: int) -> None:
    """Require a complete set of variant rows for each successful process."""
    if cell.implementation == Implementation.UPSTREAM:
        with Path(f"{cell.output_root}_{trait}.regenie").open() as table:
            header = table.readline().split()
            if any(name not in header for name in ("ID", "CHROM", "N", "BETA", "A1FREQ")):
                raise ValueError("Missing required upstream association columns.")
            cell.variant_rows = sum(bool(row.strip()) for row in table)
        if not cell.output_root.with_suffix(".log").is_file():
            raise ValueError("Upstream log missing.")
    else:
        import pyarrow.parquet

        files = sorted(cell.output_root.glob("*.run/parts/*.parquet"))
        cell.variant_rows = sum(pyarrow.parquet.ParquetFile(path).metadata.num_rows for path in files)
    if cell.variant_rows != expected:
        raise ValueError(f"Expected {expected} variant rows, read {cell.variant_rows}.")


def compare(cell: Cell, reference: Cell, phenotype: str) -> None:
    """Keep failed comparisons, including name-level evidence for mismatched row counts."""
    if cell.return_code != 0 or reference.return_code != 0:
        cell.comparison["reason"] = "Both processes must finish before numerical comparison."
        return
    try:
        from tooling.benchmark import paper_parity

        cell.comparison = paper_parity.compare_outputs(
            mode=cell.mode,
            upstream_table=Path(f"{reference.output_root}_{phenotype}.regenie"),
            upstream_log=reference.output_root.with_suffix(".log"),
            native_output_root=cell.output_root,
        )
        if cell.status != Status.PASSED or reference.status != Status.PASSED:
            cell.comparison["status"] = Status.FAILED
            issues = typing.cast("list[str]", cell.comparison["issues"])
            issues.append("Output inspection failed for at least one process.")
    except (OSError, ImportError, ValueError) as error:
        cell.comparison = {"status": Status.FAILED, "issues": [str(error)]}


def render_report(dataset: str, cells: list[Cell]) -> str:
    """Render one line per planned cell and quantitative accuracy details when available."""
    lines = [
        "# Step 2 comparison",
        "",
        dataset,
        "",
        "| Model | Implementation | Execution | Rows | Seconds | Agreement with upstream |",
        "|---|---|---|---:|---:|---|",
    ]
    for cell in cells:
        agreement = "reference" if cell.implementation == Implementation.UPSTREAM else cell.comparison["status"]
        seconds = f"{cell.seconds:.3f}" if cell.seconds is not None else "—"
        rows = cell.variant_rows if cell.variant_rows is not None else "—"
        lines.append(f"| {cell.mode} | {cell.implementation} | {cell.status} | {rows} | {seconds} | {agreement} |")
    lines.extend(["", "Each timed cell is one fresh process. The filesystem cache is uncontrolled.", ""])
    for cell in cells:
        if cell.reason:
            lines.append(f"- {cell.mode}/{cell.implementation}: {cell.reason}")
        if issues := cell.comparison.get("issues"):
            details = "; ".join(typing.cast("list[str]", issues))
            lines.append(f"- {cell.mode}/{cell.implementation} agreement: {details}")
    for cell in cells:
        if cell.mode != regenie_step2.AssociationMode.BINARY_FIRTH or "corrections" not in cell.comparison:
            continue
        totals = typing.cast("dict[str, dict[str, int] | None]", cell.comparison["corrections"])
        for source, counts in totals.items():
            if counts is not None:
                lines.append(
                    f"- {cell.implementation}, {source} Firth: {counts['correction_count']} corrections, "
                    f"{counts['correction_failure_count']} failures."
                )
    measured = [cell for cell in cells if cell.comparison.get("statistics")]
    if measured:
        lines.extend(
            [
                "",
                "| Model | Implementation | Statistic | Median abs. error | p99 | Max |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for cell in measured:
            summaries = typing.cast("dict[str, dict[str, float | None]]", cell.comparison["statistics"])
            for name, summary in summaries.items():
                errors = [summary[key] for key in ("median_abs_error", "p99_abs_error", "max_abs_error")]
                formatted = " | ".join("—" if error is None else f"{error:.6g}" for error in errors)
                lines.append(f"| {cell.mode} | {cell.implementation} | {name} | {formatted} |")
    lines.extend(["", "See `report.json` for versions, source and input hashes, commands, and per-statistic errors."])
    return "\n".join(lines) + "\n"


def main() -> int:
    """Run all selected cells, record their outcomes, and fail on incomplete required checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory.")
    parser.add_argument("--regenie", default="regenie", help="Official unmodified upstream executable.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--modes",
        nargs="+",
        type=regenie_step2.AssociationMode,
        choices=list(regenie_step2.AssociationMode),
        default=list(regenie_step2.AssociationMode),
    )
    args = parser.parse_args()
    if args.threads < 1 or len(args.modes) != len(set(args.modes)):
        parser.error("Use a positive thread count and unique model names.")
    inputs = args.inputs.resolve()
    directory = args.out.resolve()
    document = manifest.mapping(
        json.loads(inputs.read_text(), object_pairs_hook=manifest.reject_duplicate_keys), "inputs"
    )
    expected = manifest.positive_integer(document.get("expected_variant_count"), "expected_variant_count")
    dataset = manifest.text(document.get("dataset"), "dataset")
    chromosomes = document.get("chromosomes")
    if (
        not isinstance(chromosomes, list)
        or not chromosomes
        or any(str(value) not in {str(number) for number in range(1, 23)} for value in chromosomes)
    ):
        parser.error("chromosomes must list the tested autosomes (1 through 22).")
    directory.mkdir(parents=True, exist_ok=False)
    native = str(Path(sys.executable).with_name("g"))
    provenance = environment(args.regenie, native)
    hashes: dict[str, str] = {str(inputs): storage.file_digest(inputs).sha256}
    cohorts: dict[str, dict[str, int]] = {}
    cells: list[Cell] = []
    success = True
    for mode in args.modes:
        spec = read_spec(document, inputs.parent, mode, directory)
        trait = spec.phenotype_columns[0]
        input_error = ""
        cohort_key = "qt" if mode == regenie_step2.AssociationMode.QUANTITATIVE else "bt"
        if cohort_key not in cohorts:
            try:
                cohorts[cohort_key] = validate_inputs(
                    spec,
                    binary=mode != regenie_step2.AssociationMode.QUANTITATIVE,
                    expected=expected,
                    chromosomes={str(value) for value in chromosomes},
                    digests=hashes,
                )
            except (OSError, ValueError) as error:
                input_error = str(error)
                success = False
        reference = None
        for implementation in Implementation:
            cell = build_cell(
                mode,
                implementation,
                spec,
                directory=directory / mode / implementation,
                regenie=args.regenie,
                native=native,
                threads=args.threads,
            )
            cells.append(cell)
            if input_error:
                cell.reason = f"Input validation failed: {input_error}"
            elif args.plan_only:
                cell.reason = "Plan only."
            elif args.skip_gpu and implementation == Implementation.GPU:
                cell.reason = "GPU deliberately skipped."
            else:
                run_cell(cell)
                if cell.status == Status.PASSED:
                    try:
                        inspect_output(cell, trait, expected)
                    except (OSError, ValueError, ImportError) as error:
                        cell.status, cell.reason = Status.FAILED, str(error)
                success &= cell.status == Status.PASSED
            if implementation == Implementation.UPSTREAM:
                reference = cell
            elif reference is not None:
                compare(cell, reference, trait)
                success &= cell.comparison["status"] != Status.FAILED
    result = {
        "schema_version": 1,
        "dataset": dataset,
        "created_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "environment": provenance,
        "input_sha256": hashes,
        "sample_counts": cohorts,
        "expected_variant_count": expected,
        "firth_p_threshold": FIRTH_THRESHOLD,
        "firth_se": False,
        "minimum_minor_allele_count": MINIMUM_MINOR_ALLELE_COUNT,
        "threads": args.threads,
        "block_size": BLOCK_SIZE,
        "cache": "new process and empty per-cell JAX cache; OS uncontrolled",
        "cells": [dataclasses.asdict(cell) for cell in cells],
    }
    (directory / "report.json").write_text(json.dumps(result, indent=2, default=str, allow_nan=False) + "\n")
    (directory / "commands.sh").write_text(
        "#!/bin/sh\nset -eu\n" + "\n".join(shlex.join(c.command) for c in cells) + "\n"
    )
    markdown = render_report(dataset, cells)
    (directory / "report.md").write_text(markdown)
    print(markdown)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
