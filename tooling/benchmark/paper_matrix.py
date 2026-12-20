"""Run and audit three matched Step 2 models against the official REGENIE executable."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import enum
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import typing
from pathlib import Path

from tooling.benchmark import bgen_counts, prepare_open, regenie_step2, variant_panel
from tooling.common import g_regenie
from tooling.workbench import manifest, outputs, preflight, profile, storage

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
    native_evidence: dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class NativeInputs:
    """Per-trait input identities and ordered complete cases fixed before the first process."""

    spec: g_regenie.RegenieInputSpec
    sample_count: int
    sample_set_fingerprint: str
    files: dict[str, storage.FileDigest]
    predictions: prepare_open.Step1Outputs


@dataclasses.dataclass(frozen=True)
class Step1Command:
    """Training sources and output prefix bound by a validated Step 1 command."""

    training_sources: set[str]
    output_prefix: Path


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


def step1_option_values(command: list[str], option: str) -> list[str]:
    """Collect every recorded occurrence, including inline assignments."""
    values: list[str] = []
    for index, argument in enumerate(command):
        name, separator, value = argument.partition("=")
        if name != option:
            continue
        if not separator:
            value = command[index + 1] if index + 1 < len(command) else ""
        if not value or value.startswith("--"):
            raise ValueError(f"Missing Step 1 value for {option}.")
        values.append(value)
    return values


def step1_training_sources(arguments: list[str], sources: dict[str, manifest.JsonValue]) -> set[str]:
    """Bind each recorded panel and filter path to an unambiguous frozen basename."""
    beds = step1_option_values(arguments, "--bed")
    pgens = step1_option_values(arguments, "--pgen")
    bgens = step1_option_values(arguments, "--bgen")
    if len(beds) + len(pgens) + len(bgens) != 1:
        raise ValueError("Step 1 requires one training panel.")
    paths: dict[str, Path] = {}

    def require_source(value: str, label: str) -> None:
        path = Path(manifest.text(value, label))
        if path.name in {"", ".."} or path.name not in sources:
            raise ValueError(f"Step 1 {label} lacks a matching source hash for {path.name!r}.")
        if paths.setdefault(path.name, path) != path:
            raise ValueError(f"Ambiguous Step 1 source basename: {path.name}.")

    if beds:
        for suffix in ("bed", "bim", "fam"):
            require_source(f"{beds[0]}.{suffix}", "BED panel")
    elif pgens:
        for suffix in ("pgen", "pvar", "psam"):
            component = f"{pgens[0]}.{suffix}"
            name = Path(component).name
            if suffix != "pgen" and name not in sources and f"{name}.gz" in sources:
                component += ".gz"
            require_source(component, "PGEN panel")
    else:
        require_source(bgens[0], "BGEN panel")

    for option in ("--sample", "--bgi", "--keep", "--remove", "--extract", "--exclude"):
        values = step1_option_values(arguments, option)
        if not values:
            continue
        if len(values) != 1:
            raise ValueError(f"Repeated Step 1 option {option}.")
        if option in {"--sample", "--bgi"}:
            if not bgens:
                raise ValueError(f"Step 1 {option} requires a BGEN panel.")
            require_source(values[0], option)
        else:
            for value in values[0].split(","):
                require_source(value, option)
    return set(paths)


def verify_step1_command(
    command: manifest.JsonValue, document: dict[str, manifest.JsonValue], prefix: str, directory: Path
) -> Step1Command:
    """Check the recorded model, training source names and output prefix."""
    if not isinstance(command, list) or not command:
        raise ValueError(f"Missing Step 1 command for {prefix}.")
    arguments = [manifest.text(value, "Step 1 argument") for value in command]
    if arguments[0].startswith("-"):
        raise ValueError(f"Missing Step 1 command executable for {prefix}.")
    flags = [value for value in arguments if value.partition("=")[0] in {"--qt", "--bt", "--cc12"}]
    expected_flags = ["--qt"] if prefix == "qt" else ["--bt", "--cc12"]
    if step1_option_values(arguments, "--step") != ["1"] or sorted(flags) != expected_flags:
        raise ValueError(f"Missing Step 1 command or inconsistent trait coding for {prefix}.")

    phenotype = manifest.safe_name(document.get(f"{prefix}_column"), f"{prefix}_column")
    covariates = manifest.names(document.get("covariate_columns"), "covariate_columns", allow_empty=False)
    for option, key, expected in (
        ("--pheno", f"{prefix}_phenotypes", (phenotype,)),
        ("--covar", "covariates", covariates),
    ):
        paths = step1_option_values(arguments, f"{option}File")
        expected_path = (directory / manifest.text(document.get(key), key)).resolve()
        if len(paths) != 1 or (directory / paths[0]).resolve() != expected_path:
            raise ValueError(f"Step 1 {option}File does not match the {prefix} analysis.")
        columns = step1_option_values(arguments, f"{option}Col")
        lists = step1_option_values(arguments, f"{option}ColList")
        if not ((tuple(columns) == expected and not lists) or (not columns and lists == [",".join(expected)])):
            raise ValueError(f"Step 1 {option} column selection does not match the {prefix} analysis.")

    sources = step1_training_sources(arguments, manifest.mapping(document.get("source_sha256"), "source_sha256"))
    prefixes = step1_option_values(arguments, "--out")
    if len(prefixes) != 1 or prefixes[0].rpartition("/")[2] in {"", ".", ".."}:
        raise ValueError(f"Step 1 requires one --out prefix for {prefix}.")
    return Step1Command(sources, directory / prefixes[0])


def verify_step1_source_files(
    document: dict[str, manifest.JsonValue], directory: Path, required: set[str], digests: dict[str, str]
) -> None:
    """Verify mapped local copies of Step 1 sources and retain them for the post-run check."""
    files = manifest.mapping(document["step1_source_files"], "step1_source_files")
    sources = manifest.mapping(document.get("source_sha256"), "source_sha256")
    if missing := required - files.keys():
        raise ValueError(f"Missing step1_source_files entries: {', '.join(sorted(missing))}.")
    root = directory.resolve()
    for name, value in files.items():
        if not name or name == ".." or Path(name).name != name or name not in sources:
            raise ValueError(f"Unknown Step 1 source basename: {name!r}.")
        relative = Path(manifest.text(value, f"step1_source_files.{name}"))
        source = root / relative
        if relative.is_absolute() or ".." in relative.parts or not source.resolve().is_relative_to(root):
            raise ValueError(f"Step 1 source {name} must be relative to and inside the manifest directory.")
        if str(source) not in digests:
            digests[str(source)] = storage.file_digest(source).sha256
        if digests[str(source)] != sources[name]:
            raise ValueError(f"Step 1 source SHA-256 mismatch for {name}.")


def verify_step1_receipt(
    path: Path,
    document: dict[str, manifest.JsonValue],
    prefix: str,
    *,
    strict: bool = False,
    digests: dict[str, str] | None = None,
) -> Path | None:
    """Match the analysis to one successful preparation and return its strict output prefix."""
    history = json.loads(path.read_text(), object_pairs_hook=manifest.reject_duplicate_keys)
    if not isinstance(history, list):
        raise ValueError("Step 1 history must contain a list of invocations.")
    matching = [entry for entry in history if isinstance(entry, dict) and entry.get("trait") == prefix]
    if len(matching) != 1 or type(matching[0].get("return_code")) is not int or matching[0]["return_code"] != 0:
        raise ValueError(f"Missing unique successful Step 1 invocation for {prefix}.")
    frozen = manifest.mapping(matching[0].get("inputs"), "Step 1 inputs")
    # Legacy preparations can pin a count without a panel. Either panel marker
    # on either side requires the complete, typed binding before value equality.
    panel_markers = {"variant_panel", "variant_panel_sha256"}
    if panel_markers.intersection(document) or panel_markers.intersection(frozen):
        for inputs in (document, frozen):
            manifest.text(inputs.get("variant_panel"), "Step 1 variant_panel")
            digest = manifest.text(inputs.get("variant_panel_sha256"), "Step 1 variant_panel_sha256")
            if not manifest.SHA256_PATTERN.fullmatch(digest):
                raise ValueError("Invalid Step 1 variant_panel_sha256.")
            manifest.positive_integer(inputs.get("expected_variant_count"), "Step 1 expected_variant_count")
    required = {
        f"{prefix}_column",
        f"{prefix}_loco_sha256",
        f"{prefix}_phenotypes_sha256",
        f"{prefix}_predictions_sha256",
        "source_sha256",
        "step1_executable_sha256",
        "bgen_sha256",
        "sample_sha256",
        "covariates_sha256",
        "covariate_columns",
        "sample_count",
        "chromosomes",
    }
    command = None
    if strict:
        required.update(("sample_order_source", "sample_order_sha256"))
        command = verify_step1_command(matching[0].get("command"), document, prefix, path.parent)
        executable = manifest.text(frozen.get("step1_executable_sha256"), "step1_executable_sha256")
        sources = manifest.mapping(frozen.get("source_sha256"), "source_sha256")
        if not manifest.SHA256_PATTERN.fullmatch(executable) or not all(
            isinstance(digest, str) and manifest.SHA256_PATTERN.fullmatch(digest) for digest in sources.values()
        ):
            raise ValueError("Invalid source or executable SHA-256 in Step 1 receipt.")
    # Distinguish missing fields from null and preserve nested JSON scalar types.
    declared = {key: document[key] for key in frozen if key in document}
    frozen_json = json.dumps(frozen, sort_keys=True, allow_nan=False)
    if not required.issubset(frozen) or json.dumps(declared, sort_keys=True, allow_nan=False) != frozen_json:
        raise ValueError(f"Step 1 receipt does not match the {prefix} analysis.")
    if command is None:
        return None
    if "step1_source_files" in document:
        verify_step1_source_files(
            document, path.parent, command.training_sources, digests if digests is not None else {}
        )
    return command.output_prefix


def reject_panel_index(bgen: Path) -> None:
    """Exclude an unpinned index that REGENIE could discover beside the panel."""
    index = Path(f"{bgen}.bgi")
    try:
        index.lstat()
    except FileNotFoundError:
        return
    raise ValueError(f"Variant panel requires a BGEN without an adjacent .bgi index: {index}.")


def verify_variant_panel(
    path: Path,
    spec: g_regenie.RegenieInputSpec,
    header: profile.BgenHeader,
    chromosomes: set[str],
    digests: dict[str, str],
) -> None:
    """Bind the pinned receipt to the full panel, its sample order and the ordered key file."""
    reject_panel_index(spec.bgen_path)
    receipt = variant_panel.read_receipt(path)
    if receipt.selection_sha256 is not None:
        digests[str(path.with_name("selection.json"))] = receipt.selection_sha256
    if receipt.bgen_sha256 != digests[str(spec.bgen_path)]:
        raise ValueError("Variant panel bgen_sha256 mismatch.")
    if receipt.sample_sha256 != digests[str(spec.sample_path)]:
        raise ValueError("Variant panel sample_sha256 mismatch.")
    if receipt.sample_count != header.sample_count:
        raise ValueError("Variant panel sample_count differs from the full BGEN sample count.")
    if receipt.expected_variant_count != header.variant_count:
        raise ValueError("Variant panel expected_variant_count differs from the BGEN variant count.")
    if set(receipt.chromosomes) != chromosomes:
        raise ValueError("Variant panel chromosomes differ from the analysis manifest.")
    keys = path.with_name("panel.keys.tsv")
    if str(keys) not in digests:
        digests[str(keys)] = storage.file_digest(keys).sha256
    if receipt.ordered_keys_sha256 != digests[str(keys)]:
        raise ValueError("Variant panel ordered_keys_sha256 mismatch for panel.keys.tsv.")
    variant_panel.verify_matrix_layout(spec.bgen_path, header, receipt)


def validate_inputs(
    spec: g_regenie.RegenieInputSpec,
    *,
    document: dict[str, manifest.JsonValue],
    directory: Path,
    binary: bool,
    expected: int,
    chromosomes: set[str],
    digests: dict[str, str],
    strict: bool = False,
    native_inputs: dict[str, NativeInputs] | None = None,
) -> dict[str, int]:
    """Check the cohort, coding, upstream LOCO IDs and variant count before either engine runs."""
    if spec.covariate_path is None:
        raise ValueError("A covariate table is required.")
    preflight.validate_regenie_columns(spec.phenotype_columns, spec.covariate_columns)
    if strict and "step1_receipt_sha256" not in document:
        raise ValueError("Strict comparison requires step1_receipt_sha256 and step1-commands.json.")
    header = profile.read_header(spec.bgen_path)
    if header.variant_count != expected:
        raise ValueError(f"Manifest declares {expected} variants; BGEN declares {header.variant_count}.")
    samples = preflight.read_sample_identifiers(spec.sample_path, header.sample_count)
    if header.embedded_samples:
        with spec.bgen_path.open("rb") as stream:
            profile.validate_embedded_order(stream, header, samples)
    if strict or "sample_order_sha256" in document or "sample_order_source" in document:
        family_file = (directory / manifest.text(document.get("sample_order_source"), "sample_order_source")).resolve()
        source_hashes = manifest.mapping(document.get("source_sha256"), "source_sha256")
        digests[str(family_file)] = storage.file_digest(family_file).sha256
        if digests[str(family_file)] != source_hashes.get(family_file.name):
            raise ValueError("FAM digest mismatch against the preparation manifest.")
        if prepare_open.verified_sample_order(samples, family_file) != document.get("sample_order_sha256"):
            raise ValueError("Ordered FID/IID digest mismatch against the preparation manifest.")
    traits = preflight.read_selected_table(
        spec.phenotype_path, spec.phenotype_columns, binary=binary, compare_with_regenie=True
    )
    covariates = preflight.read_selected_table(
        spec.covariate_path, spec.covariate_columns, binary=False, compare_with_regenie=True
    )
    preflight.validate_regenie_identifiers(samples, traits, covariates)
    selected_indices = [
        index
        for index, sample in enumerate(samples)
        if sample in traits
        and traits[sample][0] is not None
        and sample in covariates
        and None not in covariates[sample]
    ]
    if len(selected_indices) <= len(spec.covariate_columns) + 2:
        raise ValueError("Too few complete samples in the selected phenotype/covariate intersection.")
    prediction = preflight.single_prediction_path(spec.prediction_list_path, spec.phenotype_columns[0])
    selected = (samples[index] for index in selected_indices)
    if not chromosomes.issubset(preflight.validate_loco(prediction, selected, compare_with_regenie=True)):
        raise ValueError("LOCO file lacks predictions for a declared test chromosome.")
    prefix = "bt" if binary else "qt"
    sources = {
        f"{prefix}_loco": prediction,
        f"{prefix}_predictions": spec.prediction_list_path,
        f"{prefix}_phenotypes": spec.phenotype_path,
        "covariates": spec.covariate_path,
        "sample": spec.sample_path,
        "bgen": spec.bgen_path,
    }
    # Older prepared fixtures pin only LOCO. Newly generated fixtures also
    # pin every input plus the complete history of Step 1 invocations.
    has_receipt = "step1_receipt_sha256" in document
    if has_receipt:
        sources["step1_receipt"] = directory / "step1-commands.json"
    if "variant_panel" in document or "variant_panel_sha256" in document:
        if "variant_panel" not in document or "variant_panel_sha256" not in document:
            raise ValueError("Provide both variant_panel and variant_panel_sha256.")
        sources["variant_panel"] = (directory / manifest.text(document["variant_panel"], "variant_panel")).resolve()
    for label, source in sources.items():
        if str(source) not in digests:
            digests[str(source)] = storage.file_digest(source).sha256
        key = f"{label}_sha256"
        prepared_loco = label == f"{prefix}_loco" and "step1_executable_sha256" in document
        verify_digest = has_receipt or prepared_loco or key in document
        if verify_digest and manifest.text(document.get(key), key) != digests[str(source)]:
            raise ValueError(f"{key} mismatch against the preparation manifest.")
    predictions = prepare_open.Step1Outputs(spec.prediction_list_path, prediction)
    if has_receipt:
        output_prefix = verify_step1_receipt(sources["step1_receipt"], document, prefix, strict=strict, digests=digests)
        if output_prefix is not None:
            predictions.verify_prefix(output_prefix)
            other = "qt" if binary else "bt"
            if native_inputs is not None and other in native_inputs:
                predictions.verify_distinct(native_inputs[other].predictions)
    if "variant_panel" in sources:
        verify_variant_panel(sources["variant_panel"], spec, header, chromosomes, digests)
    elif set(variant_panel.verify_matrix_layout(spec.bgen_path, header, None)) != chromosomes:
        raise ValueError("Physical BGEN chromosomes differ from the analysis manifest.")
    # Decompress the final panel only once when both quantitative and binary modes use it.
    if strict and not (native_inputs and any(item.spec.bgen_path == spec.bgen_path for item in native_inputs.values())):
        bgen_counts.verify_reference_encoding(spec.bgen_path, header)
    counts = {"source_samples": header.sample_count, "analysis_samples": len(selected_indices)}
    if binary:
        cases = sum(traits[samples[index]][0] == 2.0 for index in selected_indices)
        if cases in {0, len(selected_indices)}:
            raise ValueError("The complete-case binary sample must contain cases and controls.")
        counts.update(cases=cases, controls=len(selected_indices) - cases)
    for key, value in (("sample_count", "analysis_samples"), ("case_count", "cases"), ("control_count", "controls")):
        if value in counts and key in document and manifest.positive_integer(document[key], key) != counts[value]:
            raise ValueError(f"{key} mismatch against the preparation manifest.")
    if native_inputs is not None:
        paths = {
            "sample": spec.sample_path,
            "phenotype_file": spec.phenotype_path,
            "covariate_file": spec.covariate_path,
            "prediction_list": spec.prediction_list_path,
            "loco": prediction,
        }
        native_inputs[prefix] = NativeInputs(
            spec,
            len(selected_indices),
            preflight.fingerprint_sample_set(samples, selected_indices),
            {key: storage.FileDigest(digests[str(path)], path.stat().st_size) for key, path in paths.items()},
            predictions,
        )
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
        "g": {
            "executable": native,
            "executable_sha256": storage.file_digest(Path(native)).sha256 if Path(native).is_file() else None,
            "version": package_version("g"),
            "native_extension_sha256": native_library,
        },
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


def verify_execution_evidence(cells: list[Cell], hashes: dict[str, str], provenance: dict[str, object]) -> None:
    """Block scientific comparison of partial runs or inputs changed since preflight."""
    if not cells or any(cell.status != Status.PASSED or cell.return_code != 0 for cell in cells):
        raise ValueError("Strict comparison requires successful execution and inspection of every planned cell.")
    for name, fields in (("regenie", ("executable_sha256",)), ("g", ("executable_sha256", "native_extension_sha256"))):
        evidence = typing.cast("dict[str, object]", provenance[name])
        for field in fields:
            digest = evidence.get(field)
            if not isinstance(digest, str) or not manifest.SHA256_PATTERN.fullmatch(digest):
                raise ValueError(f"Missing {name} {field} for strict comparison.")
    recheck_input_digests(hashes)


def recheck_input_digests(hashes: dict[str, str]) -> None:
    """Verify preflight input bytes before comparing results."""
    for path, digest in hashes.items():
        if storage.file_digest(Path(path)).sha256 != digest:
            raise ValueError(f"Input changed after preflight: {path}.")


def verify_native_output(cell: Cell, expected: NativeInputs, variant_count: int) -> None:
    """Bind one completed, hash-checked native run to its requested model, device and inputs."""
    binary = cell.mode != regenie_step2.AssociationMode.QUANTITATIVE
    analysis: dict[str, manifest.JsonValue] = {
        "trait_type": "binary" if binary else "quantitative",
        "phenotype_columns": list(expected.spec.phenotype_columns),
        "covariate_columns": list(expected.spec.covariate_columns),
    }
    if binary:
        firth = cell.mode == regenie_step2.AssociationMode.BINARY_FIRTH
        analysis["binary"] = {
            "fallback_method": "firth_approximate" if firth else "score_only",
            "p_threshold": FIRTH_THRESHOLD,
        }
    identities = outputs.validate_completed_outputs(
        cell.output_root, expected.spec.phenotype_columns, variant_count, analysis=manifest.parse_analysis(analysis)
    )
    (identity,) = (entry for entry in identities if Path(entry.relative_path).name == "run_manifest.json")
    snapshot = outputs.read_output_manifest(cell.output_root / identity.relative_path)
    if snapshot.sha256 != identity.sha256:
        raise ValueError("Native manifest changed after Parquet validation.")
    plan = outputs.require_json_object(snapshot.contents["execution_plan"], "execution_plan")
    runtime = outputs.require_json_object(snapshot.contents.get("runtime"), "runtime")
    policy = outputs.require_json_object(plan.get("jax_policy"), "jax_policy")
    device = manifest.Device.CPU if cell.implementation == Implementation.CPU else manifest.Device.GPU
    if runtime.get("device") != device or policy.get("device") != device:
        raise ValueError(f"Native device differs from the requested {device} execution.")
    correction = outputs.require_json_object(plan.get("binary_correction_plan"), "binary_correction_plan")
    if correction.get("firth_se") is not False:
        raise ValueError("Native firth_se differs from the matrix configuration.")
    if (
        plan.get("sample_count") != expected.sample_count
        or plan.get("sample_set_fingerprint") != expected.sample_set_fingerprint
    ):
        raise ValueError("Native ordered sample selection differs from the complete cases.")
    if plan.get("covariate_names") != ["intercept", *expected.spec.covariate_columns]:
        raise ValueError("Native covariate_names differ from the requested columns.")
    for field in ("sample", "phenotype_file", "covariate_file"):
        outputs.validate_content_identity(plan.get(field), expected.files[field], field)
    predictions = outputs.require_json_object(plan.get("prediction_inputs"), "prediction_inputs")
    outputs.validate_content_identity(
        predictions.get("prediction_list"), expected.files["prediction_list"], "prediction_list"
    )
    files = predictions.get("loco_files")
    if not isinstance(files, list) or len(files) != 1:
        raise ValueError("Native prediction_inputs must contain exactly one LOCO file.")
    loco = outputs.require_json_object(files[0], "LOCO file")
    if loco.get("phenotype") != expected.spec.phenotype_columns[0]:
        raise ValueError("Native LOCO phenotype differs from the requested column.")
    outputs.validate_content_identity(loco, expected.files["loco"], "LOCO file")
    outputs.validate_bgen_identity(plan.get("bgen"), expected.spec.bgen_path)
    cell.native_evidence = {
        "manifest_sha256": snapshot.sha256,
        "execution_plan_hash": str(snapshot.contents["execution_plan_hash"]),
        "device": device,
        "sample_set_fingerprint": expected.sample_set_fingerprint,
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


def compare(
    cell: Cell,
    reference: Cell,
    phenotype: str,
    *,
    upstream_score_table: Path | None = None,
    native_score_root: Path | None = None,
    strict: bool = False,
    parity_scratch: Path | None = None,
) -> None:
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
            upstream_score_table=upstream_score_table,
            native_score_root=native_score_root,
            firth_p_threshold=FIRTH_THRESHOLD,
            strict=strict,
            parity_scratch=parity_scratch,
        )
        if strict and cell.mode == regenie_step2.AssociationMode.BINARY_FIRTH and native_score_root is None:
            cell.comparison["status"] = Status.FAILED
            issues = typing.cast("list[str]", cell.comparison.setdefault("issues", []))
            issues.append("Strict Firth comparison requires native score-only output from the same device.")
        if cell.status != Status.PASSED or reference.status != Status.PASSED:
            cell.comparison["status"] = Status.FAILED
            issues = typing.cast("list[str]", cell.comparison["issues"])
            issues.append("Output inspection failed for at least one process.")
    except (OSError, ImportError, ValueError) as error:
        cell.comparison = {"status": Status.FAILED, "issues": [str(error)]}


def render_report(
    dataset: str, cells: list[Cell], *, strict: bool = False, evidence_error: str = "", disk_parity: bool = False
) -> str:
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
    if disk_parity:
        lines.append("SQLite storage selected for numerical comparisons.")
    if strict:
        lines.append("Strict comparison requires verified inputs and all requested CPU and GPU executions.")
    if evidence_error:
        lines.append(f"Comparison blocked. {evidence_error}")
    for cell in cells:
        if cell.reason:
            lines.append(f"- {cell.mode}/{cell.implementation}: {cell.reason}")
        if issues := cell.comparison.get("issues"):
            details = "; ".join(typing.cast("list[str]", issues))
            lines.append(f"- {cell.mode}/{cell.implementation} agreement: {details}")
    for cell in cells:
        if cell.mode != regenie_step2.AssociationMode.BINARY_FIRTH or "corrections" not in cell.comparison:
            continue
        if "firth_candidates" in cell.comparison:
            candidates = typing.cast("dict[str, object]", cell.comparison["firth_candidates"])
            lines.append(
                f"- {cell.implementation} candidate membership {candidates['status']}. "
                f"Checked {candidates.get('checked', '-')}, ambiguous {candidates.get('ambiguous', '-')}, "
                f"mismatched {candidates.get('mismatched', '-')}."
            )
        if "native_firth_candidates" in cell.comparison:
            native_candidates = typing.cast("dict[str, object]", cell.comparison["native_firth_candidates"])
            lines.append(
                f"- {cell.implementation} native score-only membership {native_candidates['status']}. "
                f"Checked {native_candidates.get('checked', '-')}, "
                f"mismatched {native_candidates.get('mismatched', '-')}."
            )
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


def parity_scratch_directory(value: str) -> Path:
    """Resolve an existing directory before any matrix inputs or outputs are opened."""
    directory = Path(value)
    if not value or not directory.is_dir():
        raise argparse.ArgumentTypeError("Choose an existing directory for temporary SQLite files.")
    try:
        with tempfile.TemporaryDirectory(dir=directory, prefix="g-parity-check-"):
            return directory.resolve()
    except OSError as error:
        raise argparse.ArgumentTypeError(f"Cannot create a temporary directory under {directory}") from error


def main() -> int:
    """Run all selected cells, record their outcomes, and fail on incomplete required checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument(
        "--inputs-sha256",
        action="append",
        help="With --strict, require the exact inputs.json SHA-256 retained independently after preparation.",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory.")
    parser.add_argument("--regenie", default="regenie", help="Official unmodified upstream executable.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--parity-scratch",
        type=parity_scratch_directory,
        metavar="PATH",
        help=(
            "Compare results using a temporary SQLite database under an existing private directory on local disk. "
            "The default comparison runs in memory."
        ),
    )
    parser.add_argument(
        "--strict", action="store_true", help="Require pinned Step 1, ordered samples and all CPU/GPU results."
    )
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
    if args.strict and (args.plan_only or args.skip_gpu):
        parser.error("--strict requires all implementations. Omit --skip-gpu and --plan-only.")
    score_mode = regenie_step2.AssociationMode.BINARY_SCORE
    firth_mode = regenie_step2.AssociationMode.BINARY_FIRTH
    if args.strict and firth_mode in args.modes and score_mode not in args.modes:
        parser.error("--strict requires bt_score alongside bt_firth.")
    inputs = args.inputs.resolve()
    directory = args.out.resolve()
    pins: list[str] = args.inputs_sha256 or []
    if pins and (not args.strict or len(pins) != 1 or not manifest.SHA256_PATTERN.fullmatch(pins[0])):
        parser.error("--inputs-sha256 requires --strict and exactly one lowercase SHA-256 digest.")
    contents = inputs.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if pins and digest != pins[0]:
        parser.error("--inputs-sha256 mismatch against the supplied inputs file.")
    document = manifest.mapping(json.loads(contents, object_pairs_hook=manifest.reject_duplicate_keys), "inputs")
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
    hashes: dict[str, str] = {str(inputs): digest}
    cohorts: dict[str, dict[str, int]] = {}
    native_inputs: dict[str, NativeInputs] = {}
    cells: list[Cell] = []
    modes: list[regenie_step2.AssociationMode] = list(args.modes)
    if score_mode in modes and firth_mode in modes and modes.index(firth_mode) < modes.index(score_mode):
        modes.remove(score_mode)
        modes.insert(modes.index(firth_mode), score_mode)
    # A broken second trait must stop the entire matrix before the first timed run.
    specifications: dict[regenie_step2.AssociationMode, g_regenie.RegenieInputSpec] = {}
    input_error = ""
    for mode in modes:
        try:
            spec = read_spec(document, inputs.parent, mode, directory)
            specifications[mode] = spec
            cohort_key = "qt" if mode == regenie_step2.AssociationMode.QUANTITATIVE else "bt"
            if cohort_key not in cohorts:
                cohorts[cohort_key] = validate_inputs(
                    spec,
                    document=document,
                    directory=inputs.parent,
                    binary=mode != regenie_step2.AssociationMode.QUANTITATIVE,
                    expected=expected,
                    chromosomes={str(value) for value in chromosomes},
                    digests=hashes,
                    strict=args.strict,
                    native_inputs=native_inputs if args.strict else None,
                )
        except (OSError, ValueError) as error:
            input_error = str(error)
            break
    success = not input_error
    references: dict[regenie_step2.AssociationMode, Cell] = {}
    panel_keys = None
    if not input_error and "variant_panel" in document:
        panel = inputs.parent / manifest.text(document["variant_panel"], "variant_panel")
        panel_keys = panel.resolve().with_name("panel.keys.tsv")
    for mode in modes:
        if input_error:
            for implementation in Implementation:
                cells.append(
                    Cell(
                        mode,
                        implementation,
                        [],
                        directory / mode / implementation / "association",
                        reason=f"Input validation failed: {input_error}",
                    )
                )
            continue
        spec = specifications[mode]
        trait = spec.phenotype_columns[0]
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
            if args.plan_only:
                cell.reason = "Plan only."
            elif args.skip_gpu and implementation == Implementation.GPU:
                cell.reason = "GPU deliberately skipped."
            else:
                run_cell(cell)
                if cell.status == Status.PASSED:
                    try:
                        inspect_output(cell, trait, expected)
                        if panel_keys is not None and implementation == Implementation.UPSTREAM:
                            variant_panel.verify_reference_keys(
                                Path(f"{cell.output_root}_{trait}.regenie"),
                                panel_keys,
                                parity_scratch=args.parity_scratch,
                            )
                    except (OSError, ValueError, ImportError, sqlite3.Error) as error:
                        cell.status, cell.reason = Status.FAILED, str(error)
                success &= cell.status == Status.PASSED
            if implementation == Implementation.UPSTREAM:
                references[mode] = cell

    evidence_error = input_error
    if not evidence_error and not args.plan_only:
        try:
            if args.strict:
                verify_execution_evidence(cells, hashes, provenance)
                for cell in cells:
                    if cell.implementation == Implementation.UPSTREAM:
                        continue
                    prefix = "qt" if cell.mode == regenie_step2.AssociationMode.QUANTITATIVE else "bt"
                    try:
                        verify_native_output(cell, native_inputs[prefix], expected)
                    except (ValueError, OSError, RuntimeError) as error:
                        cell.status, cell.reason = Status.FAILED, str(error)
                        raise ValueError(
                            f"Invalid native output for {cell.mode}/{cell.implementation}: {error}"
                        ) from error
            elif panel_keys is not None:
                recheck_input_digests(hashes)
            if panel_keys is not None:
                reject_panel_index(specifications[modes[0]].bgen_path)
                for reference in references.values():
                    if reference.status != Status.PASSED:
                        raise ValueError(f"Unverified variant panel for {reference.mode}: {reference.reason}")
        except (ValueError, OSError) as error:
            evidence_error = str(error)
            success = False
    if not evidence_error:
        native_scores = {
            cell.implementation: cell.output_root
            for cell in cells
            if cell.mode == score_mode
            and cell.implementation != Implementation.UPSTREAM
            and cell.status == Status.PASSED
        }
        for cell in cells:
            if cell.implementation == Implementation.UPSTREAM:
                continue
            score_table = None
            trait = specifications[cell.mode].phenotype_columns[0]
            score = references.get(score_mode)
            if cell.mode == firth_mode and score is not None and score.status == Status.PASSED:
                score_table = Path(f"{score.output_root}_{trait}.regenie")
            compare(
                cell,
                references[cell.mode],
                trait,
                upstream_score_table=score_table,
                native_score_root=native_scores.get(cell.implementation) if cell.mode == firth_mode else None,
                strict=args.strict,
                parity_scratch=args.parity_scratch,
            )
            outcome = cell.comparison["status"]
            success &= outcome == Status.PASSED if args.strict else outcome != Status.FAILED
    result = {
        "schema_version": 1,
        "strict": args.strict,
        "status": Status.FAILED if not success else Status.NOT_RUN if args.plan_only else Status.PASSED,
        "evidence_error": evidence_error,
        "dataset": dataset,
        "created_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "environment": provenance,
        "input_sha256": hashes,
        "verified_loco": {key: f"{key}_loco_sha256" in document for key in cohorts},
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
    if args.parity_scratch is not None:
        result["parity_storage"] = "sqlite"
    if pins:
        result["expected_inputs_sha256"] = pins[0]
    (directory / "report.json").write_text(json.dumps(result, indent=2, default=str, allow_nan=False) + "\n")
    commands = [shlex.join(cell.command) for cell in cells if cell.return_code is not None]
    (directory / "commands.sh").write_text("#!/bin/sh\nset -eu\n" + "\n".join(commands) + "\n")
    (directory / "planned-commands.sh").write_text(
        "#!/bin/sh\nset -eu\n" + "\n".join(shlex.join(cell.command) for cell in cells if cell.command) + "\n"
    )
    markdown = render_report(
        dataset, cells, strict=args.strict, evidence_error=evidence_error, disk_parity=args.parity_scratch is not None
    )
    (directory / "report.md").write_text(markdown)
    print(markdown)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
