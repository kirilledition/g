"""Input alignment and conservative capacity planning without importing JAX."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import math
import shutil
import struct
import typing
from pathlib import Path

from tooling.workbench import manifest, profile, storage

if typing.TYPE_CHECKING:
    import collections.abc

MISSING_TOKENS = frozenset({"", "NA", "NaN", "nan", "-9"})
GIBIBYTE = 1024**3
FIRTH_CANDIDATE_CAPACITY = 1024


@dataclasses.dataclass(frozen=True)
class CapacityPlan:
    """A deliberately conservative heuristic, never an allocation guarantee."""

    chunk_variants: int
    declared_memory_bytes: int
    working_memory_budget_bytes: int
    fixed_memory_estimate_bytes: int
    correction_memory_estimate_bytes: int
    correction_preparation_estimate_bytes: int
    correction_solver_estimate_bytes: int
    padded_correction_candidate_lanes: int
    bytes_per_variant_estimate: int
    estimated_chunk_working_set_bytes: int
    firth_batch_size: int | None
    out_of_memory_guarantee: bool = False
    firth_candidate_warning: str | None = None


@dataclasses.dataclass(frozen=True)
class AlignmentReport:
    """Bind each phenotype to its ordered sample selection without reporting identifiers."""

    source_sample_count: int
    selected_sample_counts: dict[str, int]
    selected_sample_fingerprints: dict[str, str]
    prediction_chromosomes: dict[str, tuple[str, ...]]
    statistical_validity_qualified: bool = False


@dataclasses.dataclass(frozen=True)
class PreflightReport:
    """Explicit validation scope including unlocalized cloud inputs."""

    schema_version: int
    local_inputs_verified: int
    remote_inputs_pending_content_verification: int
    remote_metadata_checked: int
    required_free_disk_bytes: int
    available_free_disk_bytes: int
    header: profile.BgenHeader | None
    alignment: AlignmentReport | None
    capacity: CapacityPlan | None
    all_input_content_verified: bool
    native_genotype_validation_required: bool = True
    all_of_us_qualification: bool = False


def read_sample_identifiers(path: Path, expected_sample_count: int) -> tuple[profile.SampleIdentifier, ...]:
    """Use the shared Oxford parser and validate LOCO serialization identity."""
    result = tuple(profile.iter_sample_identifiers(path))
    if len(result) != expected_sample_count:
        raise ValueError("Oxford sample count differs from the BGEN header.")
    if len({identifier.loco_key() for identifier in result}) != len(result):
        raise ValueError("Distinct sample pairs serialize to ambiguous REGENIE LOCO header keys.")
    return result


def validate_regenie_columns(phenotypes: tuple[str, ...], covariates: tuple[str, ...]) -> None:
    """Reject selected covariates that REGENIE would silently omit from the design."""
    if not set(phenotypes).isdisjoint(covariates):
        raise ValueError("REGENIE drops covariates named after a selected phenotype. Rename the conflicting columns.")


def validate_regenie_identifiers(
    samples: tuple[profile.SampleIdentifier, ...],
    phenotypes: collections.abc.Iterable[profile.SampleIdentifier],
    covariates: collections.abc.Iterable[profile.SampleIdentifier] | None,
) -> None:
    """Reject a table pair that REGENIE would map to a different Oxford pair."""
    # REGENIE joins on FID_IID. Check even rows outside the native intersection
    # because a different placement of the separator can turn one into a match.
    by_key = {sample.loco_key(): sample for sample in samples}
    for table in (phenotypes, covariates or ()):
        for identifier in table:
            sample = by_key.get(identifier.loco_key())
            if sample is not None and sample != identifier:
                raise ValueError("A table FID/IID pair aliases a different Oxford sample in REGENIE.")


def fingerprint_sample_set(
    identifiers: tuple[profile.SampleIdentifier, ...], selected_indices: collections.abc.Sequence[int]
) -> str:
    """Match the native sample-set-v1 encoding in crates/input/src/sample/fingerprints.rs."""
    digest = hashlib.sha256()

    def update_string(value: str) -> None:
        encoded = value.encode("utf-8")
        digest.update(f"{len(encoded)}:".encode("ascii"))
        digest.update(encoded)

    sample_count = len(selected_indices)
    update_string("sample-set-v1")
    update_string("int64")
    update_string(f"({sample_count},)")
    for index in selected_indices:
        digest.update(struct.pack("<q", index))
    update_string(str(sample_count))
    for index in selected_indices:
        update_string(identifiers[index].family)
    update_string(str(sample_count))
    for index in selected_indices:
        update_string(identifiers[index].individual)
    return digest.hexdigest()


def parse_table_value(value: str, *, binary: bool = False, compare_with_regenie: bool = False) -> float:
    """Preserve float64 input precision while checking the finite float32 range."""
    if not value.isascii() or "_" in value or value != value.strip():
        raise ValueError("Selected values must use ASCII numeric notation without underscores.")
    try:
        numeric = float(value)
    except ValueError:
        # Workbench and paper runs persist this error. Do not echo the input token.
        raise ValueError("Selected numeric value is malformed.") from None
    # REGENIE v4.1 compares parsed doubles against this exact sentinel.
    if compare_with_regenie and numeric == -999.0:
        raise ValueError("REGENIE treats numeric -999 as missing. Check the input encoding before comparing results.")
    if binary:
        # The significand check also catches inexact labels that round to 1 or 2 in float64.
        significand = value.lower().partition("e")[0]
        if numeric not in (1.0, 2.0) or sum("1" <= digit <= "9" for digit in significand) != 1:
            raise ValueError("Selected binary phenotypes must use 1=control and 2=case.")
        return numeric
    try:
        result = struct.unpack("<f", struct.pack("<f", numeric))[0]
    except OverflowError as error:
        raise ValueError("Selected numeric value exceeds the finite float32 range.") from error
    if not math.isfinite(result):
        raise ValueError("Selected numeric values must be finite float32 values.")
    return numeric


def regenie_table_lines(lines: collections.abc.Iterable[str]) -> collections.abc.Iterator[str]:
    """Reject double quotes before the native CSV parser can strip them from fields."""
    for line in lines:
        if '"' in line:
            raise ValueError("REGENIE comparison requires an unquoted tab-separated table.")
        yield line


def read_selected_table(
    path: Path, columns: tuple[str, ...], *, binary: bool, compare_with_regenie: bool = False
) -> dict[profile.SampleIdentifier, tuple[float | None, ...]]:
    """Read native table values and optionally enforce REGENIE header, quoting and missing codes."""
    result: dict[profile.SampleIdentifier, tuple[float | None, ...]] = {}
    # The Rust CSV reader strips an initial BOM. REGENIE requires a literal FID.
    encoding = "utf-8" if compare_with_regenie else "utf-8-sig"
    with path.open(encoding=encoding, newline="") as source:
        records = csv.reader(regenie_table_lines(source) if compare_with_regenie else source, delimiter="\t")
        header: list[str] = []
        for row in records:
            if compare_with_regenie and row and row[0].startswith("\ufeff"):
                raise ValueError("Remove the UTF-8 byte order mark before comparison with REGENIE.")
            header = [item.strip() for item in row]
            if compare_with_regenie and header[:2] != ["FID", "IID"]:
                raise ValueError("REGENIE requires FID and IID as the first two columns on the first line.")
            if any(header):
                break
        selected = ("FID", "IID", *columns)
        if len(set(selected)) != len(selected):
            raise ValueError("Selected data columns must be unique and exclude FID and IID.")
        if any(header.count(column) != 1 for column in selected):
            raise ValueError("Tab-separated table must contain exactly one FID, IID and each selected column.")
        indexes = [header.index(column) for column in selected]
        for row_number, row in enumerate(records, start=2):
            fields = [item.strip() for item in row]
            if not any(fields):
                continue
            if max(indexes) >= len(fields):
                raise ValueError(f"Selected input table is missing a selected field at row {row_number}.")
            identifier = profile.SampleIdentifier(fields[indexes[0]], fields[indexes[1]])
            if not identifier.family or not identifier.individual:
                raise ValueError("Selected input table has empty sample identifiers.")
            if identifier in result:
                raise ValueError("Selected input table contains duplicate family/individual pairs.")
            values: list[float | None] = []
            for index in indexes[2:]:
                value = fields[index]
                if value in MISSING_TOKENS:
                    if compare_with_regenie and value not in {"NA", "nan"}:
                        raise ValueError(
                            "Ambiguous missing value for REGENIE comparison. Use NA for verified missing observations."
                        )
                    values.append(None)
                    continue
                values.append(parse_table_value(value, binary=binary, compare_with_regenie=compare_with_regenie))
            result[identifier] = tuple(values)
    return result


def normalize_chromosome(value: str) -> str:
    """Match native LOCO normalization, including irrelevant genome-wide X rows."""
    chromosome = value.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"))
    chromosome = chromosome.removeprefix("chr")
    if chromosome == "x":
        return "23"
    if chromosome.isascii() and chromosome.isdecimal() and int(chromosome) <= 2**64 - 1:
        return str(int(chromosome))
    return chromosome


def read_prediction_list(path: Path) -> dict[str, Path]:
    """Read unique phenotype mappings, keeping relative paths for the caller to resolve."""
    predictions: dict[str, Path] = {}
    with path.open(encoding="utf-8", newline="\n") as source:
        for line_number, line in enumerate(source, start=1):
            fields = profile.ascii_fields(line)
            if not fields:
                continue
            if len(fields) != 2:
                raise ValueError(f"Prediction-list row {line_number} must contain a phenotype and LOCO path.")
            phenotype, prediction = fields
            if phenotype in predictions:
                raise ValueError(
                    f"Prediction list contains duplicate phenotype at row {line_number}. "
                    "Use exactly one row per phenotype."
                )
            predictions[phenotype] = Path(prediction)
    if not predictions:
        raise ValueError("Prediction list is empty.")
    return predictions


def single_prediction_path(path: Path, phenotype: str) -> Path:
    """Require one absolute LOCO path shared by both executables in a paper comparison."""
    predictions = read_prediction_list(path)
    if len(predictions) != 1 or phenotype not in predictions:
        raise ValueError("Use a one-phenotype prediction list matching the selected column.")
    prediction = predictions[phenotype]
    if not prediction.is_absolute():
        raise ValueError("Use absolute LOCO paths in the prediction list for both executables.")
    return prediction


def validate_loco(
    path: Path, selected: collections.abc.Iterable[profile.SampleIdentifier], *, compare_with_regenie: bool = False
) -> tuple[str, ...]:
    """Validate selected LOCO membership and finite values without retaining rows."""
    expected_keys = {identifier.loco_key() for identifier in selected}
    with path.open(encoding="utf-8", newline="\n") as source:
        header = profile.ascii_fields(source.readline())
        if len(header) < 2 or header[0] != "FID_IID" or len(set(header[1:])) != len(header) - 1:
            raise ValueError("LOCO prediction header must begin FID_IID and contain unique sample keys.")
        if any("_" not in key[1:-1] for key in header[1:]):
            raise ValueError("Every LOCO header key must include nonempty family and individual identifiers.")
        if not expected_keys.issubset(header[1:]):
            raise ValueError("LOCO prediction header is missing selected phenotype samples.")
        selected_indexes = [index for index, key in enumerate(header) if index > 0 and key in expected_keys]
        chromosomes: set[str] = set()
        for position, line in enumerate(source, start=1):
            fields = profile.ascii_fields(line)
            if not fields:
                # REGENIE reads the first physical row to establish sample eligibility.
                if compare_with_regenie and position == 1:
                    raise ValueError("REGENIE requires a nonempty first LOCO prediction row.")
                continue
            if len(fields) != len(header):
                raise ValueError("LOCO prediction row has an inconsistent field count.")
            chromosome = normalize_chromosome(fields[0])
            # For chromosome k, REGENIE skips exactly k - 1 lines after the header.
            if compare_with_regenie and chromosome != str(position):
                raise ValueError("REGENIE requires each LOCO chromosome at its physical row after the header.")
            if chromosome in chromosomes:
                raise ValueError("LOCO prediction file contains duplicate chromosome rows.")
            chromosomes.add(chromosome)
            for index in selected_indexes:
                parse_table_value(fields[index], compare_with_regenie=compare_with_regenie)
    if not chromosomes:
        raise ValueError("LOCO prediction file has no chromosome rows.")
    return tuple(sorted(chromosomes))


def validate_alignment(
    job: manifest.JobManifest, paths: dict[str, Path], header: profile.BgenHeader
) -> AlignmentReport:
    """Check structural alignment and aggregate sample availability, without QC claims."""
    identifiers = read_sample_identifiers(paths["sample"], header.sample_count)
    if header.embedded_samples:
        with paths["bgen"].open("rb") as stream:
            profile.validate_embedded_order(stream, header, identifiers)
    phenotypes = read_selected_table(
        paths["pheno_file"], job.analysis.phenotype_columns, binary=job.analysis.trait_type == manifest.TraitType.BINARY
    )
    covariates = (
        read_selected_table(paths["covar_file"], job.analysis.covariate_columns, binary=False)
        if "covar_file" in paths
        else None
    )
    selected_counts: dict[str, int] = {}
    selected_fingerprints: dict[str, str] = {}
    prediction_chromosomes: dict[str, tuple[str, ...]] = {}
    for column_index, phenotype in enumerate(job.analysis.phenotype_columns):
        selected_indices = [
            index
            for index, identifier in enumerate(identifiers)
            if identifier in phenotypes
            and phenotypes[identifier][column_index] is not None
            and (
                covariates is None
                or (identifier in covariates and all(value is not None for value in covariates[identifier]))
            )
        ]
        if len(selected_indices) <= len(job.analysis.covariate_columns) + 2:
            raise ValueError("Selected phenotype has too few aligned nonmissing samples for the covariate design.")
        if (
            job.analysis.trait_type == manifest.TraitType.BINARY
            and len({phenotypes[identifiers[index]][column_index] for index in selected_indices}) != 2
        ):
            raise ValueError("Each selected binary phenotype must contain both controls and cases after alignment.")
        selected_counts[phenotype] = len(selected_indices)
        selected_fingerprints[phenotype] = fingerprint_sample_set(identifiers, selected_indices)
        prediction_chromosomes[phenotype] = validate_loco(
            paths[f"prediction:{phenotype}"], (identifiers[index] for index in selected_indices)
        )
    return AlignmentReport(
        source_sample_count=header.sample_count,
        selected_sample_counts=selected_counts,
        selected_sample_fingerprints=selected_fingerprints,
        prediction_chromosomes=prediction_chromosomes,
    )


@dataclasses.dataclass(frozen=True)
class CorrectionEstimate:
    """Worst-case grouped candidate preparation and sequential solver workspace."""

    preparation_bytes: int
    solver_bytes: int
    padded_candidate_lanes: int

    def total_bytes(self) -> int:
        """Return the combined correction working-set estimate."""
        return self.preparation_bytes + self.solver_bytes


def estimate_correction_memory(
    sample_count: int,
    phenotype_count: int,
    covariate_count: int,
    chunk_variants: int,
    firth_batch_size: int | None,
) -> CorrectionEstimate:
    """Include materialized candidates and covariate-dependent gathered designs."""
    if firth_batch_size is None:
        return CorrectionEstimate(0, 0, 0)
    candidate_count = min(FIRTH_CANDIDATE_CAPACITY, chunk_variants) * phenotype_count
    padded_count = ((candidate_count + firth_batch_size - 1) // firth_batch_size) * firth_batch_size
    # Each padded lane gathers a float64 projection and forms one coordinate
    # per covariate. Reserve eight more float64 slots per sample for weights,
    # dosages, intermediate products, residuals and reordering buffers.
    preparation_bytes = padded_count * 8 * (sample_count * (covariate_count + 8) + covariate_count)
    # Reserve eight solver slots per sample at validation precision even though
    # the inner coefficient proposal still uses float32.
    solver_bytes = sample_count * firth_batch_size * 8 * 8
    return CorrectionEstimate(preparation_bytes, solver_bytes, padded_count)


def plan_capacity(job: manifest.JobManifest, sample_count: int, variant_count: int) -> CapacityPlan:
    """Bound chunk width and Firth preparation while preserving the full cohort."""
    resources = job.resources
    memory_gib = resources.gpu_memory_gib if resources.device == manifest.Device.GPU else resources.memory_gib
    if memory_gib is None:
        raise ValueError("Declared device memory is required for capacity planning.")
    memory_bytes = int(memory_gib * GIBIBYTE)
    budget = int(memory_bytes * resources.memory_fraction)
    phenotype_count = len(job.analysis.phenotype_columns)
    covariate_count = len(job.analysis.covariate_columns) + 1
    fixed_memory = GIBIBYTE + sample_count * 8 * (covariate_count * (3 + phenotype_count) + phenotype_count * 6 + 16)
    # Budget for decoded BT dosage even when a GPU run might resolve to packed8.
    shared_value_bytes = 8 if job.analysis.trait_type == manifest.TraitType.BINARY else 4
    bytes_per_variant = sample_count * (8 * shared_value_bytes + 2 * phenotype_count * 4)
    # CHISQ and LOG10P each need four extra bytes per output row in every mode.
    bytes_per_variant += phenotype_count * 2 * (8 - 4)
    firth_batch_size = None
    if job.analysis.fallback_method == manifest.FallbackMethod.FIRTH_APPROXIMATE:
        # Each trait retains its weighted projection and square-root weights
        # alongside the score state, independently of the number of candidates.
        fixed_memory += sample_count * phenotype_count * 8 * (covariate_count + 1)
        firth_batch_size = resources.firth_batch_size
        if firth_batch_size is None:
            maximum_batch = min(256, resources.max_chunk_variants)
            candidate_batch = 1 << (maximum_batch.bit_length() - 1)
            while candidate_batch >= 1:
                estimate = estimate_correction_memory(
                    sample_count, phenotype_count, covariate_count, 1, candidate_batch
                )
                if fixed_memory + bytes_per_variant + estimate.total_bytes() <= budget:
                    firth_batch_size = candidate_batch
                    break
                candidate_batch //= 2
            if firth_batch_size is None:
                raise ValueError("Declared memory budget cannot accommodate one variant's Firth preparation.")
    # Candidate capacity grows with width until the native per-trait cap of 1024.
    # Search the monotone estimate rather than subtracting only a solver batch.
    lower_width = 0
    upper_width = min(resources.max_chunk_variants, variant_count, (2**31 - 1) // phenotype_count)
    while lower_width < upper_width:
        candidate_width = (lower_width + upper_width + 1) // 2
        correction = estimate_correction_memory(
            sample_count, phenotype_count, covariate_count, candidate_width, firth_batch_size
        )
        working_set = fixed_memory + correction.total_bytes() + candidate_width * bytes_per_variant
        if working_set <= budget and correction.padded_candidate_lanes <= 2**31 - 1:
            lower_width = candidate_width
        else:
            upper_width = candidate_width - 1
    if lower_width < 1:
        raise ValueError("Declared memory budget cannot accommodate one variant under the conservative estimate.")
    correction = estimate_correction_memory(
        sample_count, phenotype_count, covariate_count, lower_width, firth_batch_size
    )
    candidate_warning = None
    if firth_batch_size is not None and lower_width > FIRTH_CANDIDATE_CAPACITY:
        candidate_warning = (
            f"At {lower_width} variants per chunk, the aggregate Firth candidate buffer may overflow. "
            "If engine.stderr.log reports an aggregate Firth candidate count above capacity, "
            f"start a new attempt with resources.max_chunk_variants at most {FIRTH_CANDIDATE_CAPACITY} "
            "and the same threshold."
        )
    return CapacityPlan(
        chunk_variants=lower_width,
        declared_memory_bytes=memory_bytes,
        working_memory_budget_bytes=budget,
        fixed_memory_estimate_bytes=fixed_memory,
        correction_memory_estimate_bytes=correction.total_bytes(),
        correction_preparation_estimate_bytes=correction.preparation_bytes,
        correction_solver_estimate_bytes=correction.solver_bytes,
        padded_correction_candidate_lanes=correction.padded_candidate_lanes,
        bytes_per_variant_estimate=bytes_per_variant,
        estimated_chunk_working_set_bytes=fixed_memory + correction.total_bytes() + lower_width * bytes_per_variant,
        firth_batch_size=firth_batch_size,
        firth_candidate_warning=candidate_warning,
    )


def available_disk_bytes(directory: Path) -> int:
    """Inspect the nearest existing ancestor without creating a work directory."""
    directory = directory.resolve()
    while not directory.exists():
        if directory.parent == directory:
            raise ValueError("Cannot resolve an existing work-directory ancestor.")
        directory = directory.parent
    if not directory.is_dir():
        raise ValueError("Work directory or its ancestor is not a directory.")
    return shutil.disk_usage(directory).free


def estimated_disk_bytes(job: manifest.JobManifest, variant_count: int | None) -> int:
    """Reserve localization, output publication copies and compilation headroom."""
    source_bytes = sum(source.size_bytes for source in manifest.iter_input_files(job))
    output_bytes = (variant_count or 0) * len(job.analysis.phenotype_columns) * 512
    return source_bytes + output_bytes * 3 + 2 * GIBIBYTE


def input_paths(job: manifest.JobManifest) -> dict[str, Path]:
    """Return only already-local sources without performing localization."""
    result = {name: Path(source.uri) for name, source in job.inputs.items() if not source.uri.startswith("gs://")}
    result.update(
        {
            f"prediction:{entry.phenotype}": Path(entry.file.uri)
            for entry in job.predictions
            if not entry.file.uri.startswith("gs://")
        }
    )
    return result


def run_preflight(
    job: manifest.JobManifest,
    work_directory: Path,
    *,
    dry_run: bool,
    billing_project: str | None,
) -> PreflightReport:
    """Verify local inputs and optionally remote metadata, never downloading data."""
    local_count = 0
    remote_count = 0
    remote_checked = 0
    for source in manifest.iter_input_files(job):
        if source.uri.startswith("gs://"):
            remote_count += 1
            if not dry_run:
                storage.check_remote_source(source, billing_project)
                remote_checked += 1
        else:
            storage.verify_file(Path(source.uri), source)
            local_count += 1
    paths = input_paths(job)
    header = profile.read_header(paths["bgen"]) if "bgen" in paths else None
    if header is not None and (header.layout != 2 or header.sample_count <= 0 or header.variant_count <= 0):
        raise ValueError("Workbench pilot requires a nonempty BGEN Layout 2 file.")
    required_count = len(manifest.iter_input_files(job))
    alignment = validate_alignment(job, paths, header) if header is not None and len(paths) == required_count else None
    capacity = plan_capacity(job, header.sample_count, header.variant_count) if header is not None else None
    required_disk = estimated_disk_bytes(job, header.variant_count if header is not None else None)
    available_disk = available_disk_bytes(work_directory)
    if available_disk < required_disk:
        raise ValueError("Insufficient free local disk for verified inputs, estimated outputs and reserved headroom.")
    return PreflightReport(
        1,
        local_count,
        remote_count,
        remote_checked,
        required_disk,
        available_disk,
        header,
        alignment,
        capacity,
        remote_count == 0,
    )
