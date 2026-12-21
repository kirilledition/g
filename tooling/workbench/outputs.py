"""Validate completed native outputs before a Workbench attempt is published."""

from __future__ import annotations

import hashlib
import json
import stat
import typing
from dataclasses import dataclass
from pathlib import Path

from tooling.workbench import manifest as job_manifest

if typing.TYPE_CHECKING:
    from tooling.workbench import preflight, storage


@dataclass(frozen=True)
class ManifestFloat:
    """Keep the exact native JSON number spelling for the execution-plan digest."""

    text: str


def compact_plan_json(value: object) -> str:
    """Reproduce compact serde_json without rounding or reformatting floating-point tokens."""
    if isinstance(value, ManifestFloat):
        return value.text
    if isinstance(value, dict):
        fields = require_json_object(value, "execution_plan")
        entries = [f"{compact_plan_json(key)}:{compact_plan_json(fields[key])}" for key in sorted(fields)]
        return "{" + ",".join(entries) + "}"
    if isinstance(value, list):
        return "[" + ",".join(compact_plan_json(item) for item in typing.cast("list[object]", value)) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class OutputFile:
    """Content identity of a validated output file.

    Attributes:
        relative_path: File path relative to the attempt's output directory.
        sha256: SHA-256 digest of the complete file contents.
        size_bytes: Observed file length.

    """

    relative_path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class ChunkCommit:
    """Committed native variant interval and its containing Parquet part.

    Attributes:
        chunk_identifier: First variant index of the logical chunk.
        variant_start_index: Inclusive first variant index.
        variant_stop_index: Exclusive last variant index.
        row_count: Number of output rows in the logical chunk.
        chunk_file_name: Safe basename of the containing Parquet part.

    """

    chunk_identifier: int
    variant_start_index: int
    variant_stop_index: int
    row_count: int
    chunk_file_name: str


@dataclass(frozen=True)
class ResultPolicy:
    """Checked native model, correction labels and CHISQ/LOG10P precision for one run."""

    trait_type: job_manifest.TraitType
    firth_threshold: float | None
    double_precision_tests: bool


def require_json_object(value: object, context: str) -> dict[str, object]:
    """Read a JSON object without silently coercing malformed fields."""
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{context} must be a JSON object.")
    return typing.cast("dict[str, object]", value)


@dataclass(frozen=True)
class OutputManifest:
    """Parsed native manifest and the digest of the exact bytes used for validation."""

    contents: dict[str, object]
    sha256: str


def read_output_manifest(path: Path) -> OutputManifest:
    """Load one snapshot so a change before packaging cannot bypass manifest checks."""
    try:
        snapshot = path.read_bytes()
        value: object = json.loads(
            snapshot.decode("utf-8"),
            parse_float=ManifestFloat,
            object_pairs_hook=job_manifest.reject_duplicate_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read output manifest {path}: {error}") from error
    return OutputManifest(require_json_object(value, str(path)), hashlib.sha256(snapshot).hexdigest())


def require_integer(value: object, context: str) -> int:
    """Require an actual JSON integer, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer.")
    return value


def read_chunk_commits(value: object, context: str) -> tuple[ChunkCommit, ...]:
    """Read logical commits with the same geometry as the native writer."""
    if not isinstance(value, list):
        raise ValueError(f"{context} committed_chunks must be a list.")
    commits: list[ChunkCommit] = []
    identifiers: set[int] = set()
    for entry in typing.cast("list[object]", value):
        payload = require_json_object(entry, f"{context} chunk commit")
        file_name = payload.get("chunk_file_name")
        if (
            not isinstance(file_name, str)
            or Path(file_name).name != file_name
            or "/" in file_name
            or "\\" in file_name
            or "\x00" in file_name
            or not file_name.endswith(".parquet")
        ):
            raise ValueError(f"{context} has an unsafe Parquet part name.")
        commit = ChunkCommit(
            chunk_identifier=require_integer(payload.get("chunk_identifier"), f"{context} chunk_identifier"),
            variant_start_index=require_integer(payload.get("variant_start_index"), f"{context} variant_start_index"),
            variant_stop_index=require_integer(payload.get("variant_stop_index"), f"{context} variant_stop_index"),
            row_count=require_integer(payload.get("row_count"), f"{context} row_count"),
            chunk_file_name=file_name,
        )
        if commit.chunk_identifier in identifiers:
            raise ValueError(f"{context} has duplicate chunk identifiers.")
        if (
            commit.chunk_identifier != commit.variant_start_index
            or commit.variant_start_index < 0
            or commit.row_count <= 0
            or commit.variant_stop_index - commit.variant_start_index != commit.row_count
        ):
            raise ValueError(f"{context} has inconsistent chunk range or row_count.")
        identifiers.add(commit.chunk_identifier)
        commits.append(commit)
    return tuple(sorted(commits, key=lambda commit: commit.variant_start_index))


def collect_output_files(output_root: Path) -> tuple[Path, ...]:
    """Enumerate ordinary output files while rejecting filesystem links."""
    if output_root.is_symlink() or not output_root.is_dir():
        raise ValueError("Output root must be an existing ordinary directory without symlinks.")
    directories = [output_root]
    files: list[Path] = []
    while directories:
        directory = directories.pop()
        for path in sorted(directory.iterdir()):
            file_mode = path.lstat().st_mode
            if stat.S_ISLNK(file_mode):
                raise ValueError(f"Output contains a symlink: {path}")
            if stat.S_ISDIR(file_mode):
                directories.append(path)
            elif stat.S_ISREG(file_mode):
                files.append(path)
            else:
                raise ValueError(f"Output contains a non-regular file: {path}")
    return tuple(sorted(files))


def validate_parquet_part(
    path: Path,
    expected_commits: tuple[ChunkCommit, ...],
    execution_plan_hash: str,
    sample_count: int,
    policy: ResultPolicy,
) -> None:
    """Check framing, chunk metadata, the execution plan hash, schema and every data page.

    Direct callers load PyArrow here. The runner also checks that the validator
    loads before launching a real analysis. Planning and input preflight stay lazy.
    """
    size_bytes = path.stat().st_size
    if size_bytes < 12:
        raise ValueError(f"Parquet part is empty or truncated: {path}")
    with path.open("rb") as source:
        header = source.read(4)
        source.seek(-8, 2)
        trailer = source.read(8)
    footer_length = int.from_bytes(trailer[:4], "little")
    if header != b"PAR1" or trailer[4:] != b"PAR1" or not 0 < footer_length <= size_bytes - 12:
        raise ValueError(f"Parquet part has invalid magic or footer length: {path}")

    try:
        import pyarrow as pa
        import pyarrow.parquet

        from tooling.workbench import association_rows
    except ImportError as error:
        raise RuntimeError("Output validation requires pyarrow; install the Workbench tooling dependencies.") from error

    try:
        with pyarrow.parquet.ParquetFile(path, page_checksum_verification=True) as reader:
            metadata = reader.metadata
            validate_part_metadata(path, expected_commits, execution_plan_hash, metadata.num_rows, metadata.metadata)
            association_rows.validate_association_rows(reader, path, sample_count, policy)
    except (OSError, pa.ArrowException) as error:
        raise ValueError(f"Cannot decode Parquet part {path}: {error}") from error


def validate_part_metadata(
    path: Path,
    expected_commits: tuple[ChunkCommit, ...],
    execution_plan_hash: str,
    row_count: int,
    metadata: dict[bytes, bytes] | None,
) -> None:
    """Check the footer against its native phenotype manifest before reading the first batch."""
    expected_rows = sum(commit.row_count for commit in expected_commits)
    if row_count != expected_rows:
        raise ValueError(f"Parquet footer row count differs from committed rows: {path}")
    footer_metadata = metadata or {}
    commit_text = footer_metadata.get(b"g.output.chunk_commits")
    if commit_text is None:
        raise ValueError(f"Parquet footer is missing g.output.chunk_commits: {path}")
    try:
        footer_value: object = json.loads(commit_text, object_pairs_hook=job_manifest.reject_duplicate_keys)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Parquet footer has malformed chunk commits: {path}") from error
    footer_commits = read_chunk_commits(footer_value, str(path))
    if footer_commits != expected_commits:
        raise ValueError(f"Parquet footer chunk commits differ from the manifest: {path}")
    if footer_metadata.get(b"g.output.execution_plan_hash") != execution_plan_hash.encode("ascii"):
        raise ValueError(f"Parquet footer has a missing or mismatched execution_plan_hash: {path}")


def hash_output_file(path: Path, output_root: Path) -> OutputFile:
    """Hash an ordinary output file and detect changes during hashing."""
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"Output is no longer an ordinary file: {path}")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    after = path.stat(follow_symlinks=False)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError(f"Output changed during hashing: {path}")
    return OutputFile(relative_path=path.relative_to(output_root).as_posix(), sha256=digest, size_bytes=after.st_size)


def validate_binary_backend(
    execution_plan: dict[str, object], policy: dict[str, object], path: Path, *, allow_firth: bool
) -> None:
    """Bind orientation policies to the resolved backend and correction method."""
    backend = require_json_object(execution_plan.get("association_backend"), "association_backend")
    genotype_format = backend.get("genotype_format")
    if genotype_format == "dosage" and backend.get("kind") == "jax_dosage":
        if policy.get("binary_dosage_precision_policy") != "oriented_before_rounding_all_widths_v2":
            raise ValueError(f"Invalid binary_dosage_precision_policy: {path}")
    elif genotype_format == "packed8" and backend.get("kind") == "jax_packed8":
        if "binary_dosage_precision_policy" in policy:
            raise ValueError(f"Unexpected binary_dosage_precision_policy for packed8: {path}")
    else:
        raise ValueError(f"Invalid binary association_backend: {path}")
    if allow_firth and genotype_format == "packed8":
        if policy.get("binary_firth_packed8_policy") != "orient_numerator_before_float32_v1":
            raise ValueError(f"Invalid binary_firth_packed8_policy: {path}")
    elif "binary_firth_packed8_policy" in policy:
        raise ValueError(f"Unexpected binary_firth_packed8_policy outside packed8 Firth: {path}")


def validate_binary_policy(
    execution_plan: dict[str, object], correction: dict[str, object], path: Path, *, allow_firth: bool
) -> float | None:
    """Validate binary score and Firth policies and return the active threshold."""
    policy = require_json_object(execution_plan.get("jax_policy"), "jax_policy")
    if policy.get("binary_covariate_policy") != "centered_scaled_qr_exact_binary_scales_v4":
        raise ValueError(f"Invalid binary_covariate_policy: {path}")
    if policy.get("binary_score_validity_policy") != "weighted_qr_float64_integer_accumulation_v4":
        raise ValueError(f"Invalid binary_score_validity_policy: {path}")
    if allow_firth:
        if policy.get("binary_firth_selection_policy") != "strict_float64_log10p_v1":
            raise ValueError(f"Invalid binary_firth_selection_policy: {path}")
        if policy.get("binary_firth_projection_policy") != "weighted_residual_float64_v1":
            raise ValueError(f"Invalid binary_firth_projection_policy: {path}")
    elif "binary_firth_selection_policy" in policy:
        raise ValueError(f"Unexpected binary_firth_selection_policy for score-only analysis: {path}")
    elif "binary_firth_projection_policy" in policy:
        raise ValueError(f"Unexpected binary_firth_projection_policy for score-only analysis: {path}")
    validate_binary_backend(execution_plan, policy, path, allow_firth=allow_firth)
    token = correction.get("p_threshold")
    threshold = float(token.text) if isinstance(token, ManifestFloat) else None
    if threshold is None or not 0 < threshold < 1:
        raise ValueError(f"Invalid native Firth threshold: {path}")
    if allow_firth:
        return threshold
    # Score-only runs omit p_threshold in TOML and must use the native default.
    if threshold != 0.05:
        raise ValueError(f"Unexpected inactive Firth threshold for score-only analysis: {path}")
    return None


def validate_result_policy(
    execution_plan: dict[str, object],
    writer: dict[str, object],
    analysis: job_manifest.Analysis | None,
    path: Path,
    *,
    allow_legacy_quantitative: bool,
) -> ResultPolicy:
    """Bind the correction policy and exact physical statistic types to the requested model."""
    mode = execution_plan.get("association_mode")
    binary = mode == "regenie2_binary"
    if not binary and mode != "regenie2_linear":
        raise ValueError(f"Invalid native association_mode: {path}")
    policy = execution_plan.get("jax_policy")
    if not binary and isinstance(policy, dict) and "binary_firth_packed8_policy" in policy:
        raise ValueError(f"Unexpected binary_firth_packed8_policy for quantitative analysis: {path}")
    correction = require_json_object(execution_plan.get("binary_correction_plan"), "binary_correction_plan")
    method = correction.get("method")
    allow_firth = binary and method == job_manifest.FallbackMethod.FIRTH_APPROXIMATE
    if not allow_firth and method != job_manifest.FallbackMethod.SCORE_ONLY:
        raise ValueError(f"Invalid native correction method: {path}")
    trait_type = job_manifest.TraitType.BINARY if binary else job_manifest.TraitType.QUANTITATIVE
    if analysis is not None and (trait_type != analysis.trait_type or (binary and method != analysis.fallback_method)):
        raise ValueError(f"Native association or correction method differs from requested analysis: {path}")
    firth_threshold = (
        validate_binary_policy(execution_plan, correction, path, allow_firth=allow_firth) if binary else None
    )
    if analysis is not None and allow_firth and firth_threshold != analysis.p_threshold:
        raise ValueError(f"Native Firth threshold differs from requested analysis: {path}")
    scalar = "result_statistic_dtype"
    per_column = "result_statistic_dtypes"
    uniform_float32 = writer.get(scalar) == "float32" and per_column not in writer
    if not binary and allow_legacy_quantitative and uniform_float32:
        return ResultPolicy(trait_type, firth_threshold=None, double_precision_tests=False)
    if scalar in writer or writer.get(per_column) != {
        "BETA": "float32",
        "SE": "float32",
        "CHISQ": "float64",
        "LOG10P": "float64",
    }:
        raise ValueError(f"Invalid result_statistic_dtypes: {path}")
    return ResultPolicy(trait_type, firth_threshold=firth_threshold, double_precision_tests=True)


@dataclass(frozen=True)
class ExpectedInputs:
    """Inputs and sample selections fixed before the native subprocess starts."""

    job: job_manifest.JobManifest
    alignment: preflight.AlignmentReport
    bgen_path: Path
    prediction_list: storage.FileDigest


def validate_content_identity(
    value: object, expected: job_manifest.InputFile | storage.FileDigest, context: str
) -> None:
    """Check the native digest and byte count against the localized input contract."""
    identity = require_json_object(value, context)
    if (
        identity.get("content_hash_algorithm") != "sha256"
        or identity.get("content_sha256") != expected.sha256
        or require_integer(identity.get("size"), f"{context} size") != expected.size_bytes
    ):
        raise ValueError(f"Native {context} differs from the requested input.")


def validate_bgen_identity(value: object, path: Path) -> None:
    """Match the native open file to the local BGEN already rehashed by the runner."""
    identity = require_json_object(value, "bgen")
    metadata = path.stat()
    fields = {
        "size": metadata.st_size,
        "device": metadata.st_dev,
        "inode": metadata.st_ino,
        "mtime_ns": metadata.st_mtime_ns,
        "ctime_ns": metadata.st_ctime_ns,
    }
    if (
        identity.get("content_hash_algorithm") != "opened-file-identity"
        or identity.get("configured_path") != str(path)
        or identity.get("path") != str(path.resolve(strict=True))
        or any(require_integer(identity.get(key), f"bgen {key}") != expected for key, expected in fields.items())
    ):
        raise ValueError("Native BGEN identity differs from the localized input.")


def validate_prediction_inputs(value: object, sample_fingerprint: str, expected: ExpectedInputs) -> None:
    """Require exactly the named LOCO files for the native group with this selection."""
    predictions = require_json_object(value, "prediction_inputs")
    validate_content_identity(predictions.get("prediction_list"), expected.prediction_list, "prediction_list")
    remaining = {
        entry.phenotype: entry.file
        for entry in expected.job.predictions
        if expected.alignment.selected_sample_fingerprints[entry.phenotype] == sample_fingerprint
    }
    files = predictions.get("loco_files")
    if not isinstance(files, list) or len(files) != len(remaining):
        raise ValueError("Native LOCO file count differs from the expected sample group.")
    for entry in files:
        identity = require_json_object(entry, "loco_files entry")
        phenotype = identity.get("phenotype")
        if not isinstance(phenotype, str) or phenotype not in remaining:
            raise ValueError("Native LOCO file has a duplicate or unexpected phenotype for its sample group.")
        validate_content_identity(identity, remaining.pop(phenotype), f"LOCO file for {phenotype}")


def validate_input_binding(execution_plan: dict[str, object], phenotype: str, expected: ExpectedInputs) -> None:
    """Compare the output plan to the independent preflight for this phenotype."""
    fingerprint = expected.alignment.selected_sample_fingerprints[phenotype]
    if execution_plan.get("multi_phenotype_sample_mode") != "per-phenotype":
        raise ValueError("Native sample mode differs from the requested per-phenotype selection.")
    if execution_plan.get("sample_count") != expected.alignment.selected_sample_counts[phenotype]:
        raise ValueError(f"Native sample_count differs from preflight for {phenotype}.")
    if execution_plan.get("sample_set_fingerprint") != fingerprint:
        raise ValueError(f"Native sample_set_fingerprint differs from preflight for {phenotype}.")
    if execution_plan.get("covariate_names") != ["intercept", *expected.job.analysis.covariate_columns]:
        raise ValueError("Native covariate_names differ from the requested columns.")
    inputs = expected.job.inputs
    validate_bgen_identity(execution_plan.get("bgen"), expected.bgen_path)
    validate_content_identity(execution_plan.get("sample"), inputs["sample"], "sample")
    validate_content_identity(execution_plan.get("phenotype_file"), inputs["pheno_file"], "phenotype_file")
    if "covar_file" in inputs:
        validate_content_identity(execution_plan.get("covariate_file"), inputs["covar_file"], "covariate_file")
    elif execution_plan.get("covariate_file") is not None:
        raise ValueError("Native output has an unexpected covariate_file.")
    validate_prediction_inputs(execution_plan.get("prediction_inputs"), fingerprint, expected)


def validate_completed_outputs(
    output_root: Path,
    phenotype_columns: tuple[str, ...],
    variant_count: int,
    *,
    analysis: job_manifest.Analysis | None = None,
    expected_inputs: ExpectedInputs | None = None,
    allow_legacy_quantitative: bool = False,
) -> tuple[OutputFile, ...]:
    """Require complete native results and return content identities for upload.

    Args:
        output_root: Attempt directory containing the native trait run directories.
        phenotype_columns: Exact phenotype names expected from this attempt.
        variant_count: Number of source variants expected in every phenotype output.
        analysis: Requested model and correction policy when checking a Workbench job.
        expected_inputs: Localized job and independent selection required before publication.
        allow_legacy_quantitative: Accept an all-Float32 QT archive for read-only count audits.

    Returns:
        Content identities for every ordinary output file, sorted by relative path.

    Raises:
        ValueError: Outputs are incomplete, inconsistent or unsafe to publish.
        RuntimeError: The output-validation dependency is unavailable.

    """
    if not phenotype_columns or len(set(phenotype_columns)) != len(phenotype_columns):
        raise ValueError("Expected phenotype names must be nonempty and unique.")
    if isinstance(variant_count, bool) or variant_count <= 0:
        raise ValueError("Expected variant_count must be a positive integer.")
    if allow_legacy_quantitative and (
        expected_inputs is not None or analysis is None or analysis.trait_type != job_manifest.TraitType.QUANTITATIVE
    ):
        raise ValueError("Legacy quantitative output is restricted to read-only quantitative audits.")
    if expected_inputs is not None:
        requested = expected_inputs.job.analysis
        if phenotype_columns != requested.phenotype_columns or (analysis is not None and analysis != requested):
            raise ValueError("Expected analysis differs from the localized job.")
        analysis = requested
    files = collect_output_files(output_root)
    manifests = tuple(path for path in files if path.name == "run_manifest.json")
    if len(manifests) != len(phenotype_columns):
        raise ValueError("Output manifest count differs from the expected phenotype count.")
    observed_phenotypes: set[str] = set()
    result_policy: ResultPolicy | None = None
    expected_digests: dict[Path, str] = {}
    for manifest_path in manifests:
        snapshot = read_output_manifest(manifest_path)
        expected_digests[manifest_path] = snapshot.sha256
        manifest = snapshot.contents
        if manifest.get("status") != "completed":
            raise ValueError(f"Output manifest is not completed: {manifest_path}")
        execution_plan = require_json_object(manifest.get("execution_plan"), f"{manifest_path} execution_plan")
        phenotype_name = execution_plan.get("phenotype_name")
        if (
            not isinstance(phenotype_name, str)
            or phenotype_name not in phenotype_columns
            or phenotype_name in observed_phenotypes
        ):
            raise ValueError(f"Output manifest has an unexpected or duplicate phenotype: {manifest_path}")
        if require_integer(execution_plan.get("variant_count"), f"{manifest_path} variant_count") != variant_count:
            raise ValueError(f"Output manifest variant_count differs from the expected input: {manifest_path}")
        writer = require_json_object(execution_plan.get("output_writer"), f"{manifest_path} output_writer")
        if writer.get("parquet_part_binding") != "execution_plan_hash_sha256_v2":
            raise ValueError(f"Output manifest has a missing or unsupported parquet_part_binding: {manifest_path}")
        execution_plan_hash = manifest.get("execution_plan_hash")
        plan_bytes = compact_plan_json(execution_plan).encode("utf-8")
        if not isinstance(execution_plan_hash, str) or execution_plan_hash != hashlib.sha256(plan_bytes).hexdigest():
            raise ValueError(f"Output manifest has a missing or invalid execution_plan_hash: {manifest_path}")
        sample_count = require_integer(execution_plan.get("sample_count"), "sample_count")
        if sample_count <= 0:
            raise ValueError(f"Invalid native sample_count: {manifest_path}")
        if expected_inputs is not None:
            validate_input_binding(execution_plan, phenotype_name, expected_inputs)
        policy = validate_result_policy(
            execution_plan, writer, analysis, manifest_path, allow_legacy_quantitative=allow_legacy_quantitative
        )
        if result_policy is not None and result_policy != policy:
            raise ValueError(f"Native result policies differ between phenotypes: {manifest_path}")
        result_policy = policy
        observed_phenotypes.add(phenotype_name)
        commits = read_chunk_commits(manifest.get("committed_chunks"), str(manifest_path))
        next_variant_index = 0
        commits_by_part: dict[str, list[ChunkCommit]] = {}
        for commit in commits:
            if commit.variant_start_index != next_variant_index:
                raise ValueError(f"Committed chunks have gaps or overlaps: {manifest_path}")
            next_variant_index = commit.variant_stop_index
            commits_by_part.setdefault(commit.chunk_file_name, []).append(commit)
        if next_variant_index != variant_count:
            raise ValueError(f"Committed chunks do not cover the full variant range: {manifest_path}")
        parts_directory = manifest_path.parent / "parts"
        if not parts_directory.is_dir():
            raise ValueError(f"Output parts directory is missing: {parts_directory}")
        observed_parts = {path for path in files if path.parent == parts_directory}
        expected_parts = {parts_directory / file_name for file_name in commits_by_part}
        receipts = {parts_directory / f".{file_name}.sha256" for file_name in commits_by_part}
        if observed_parts - receipts != expected_parts:
            raise ValueError(f"Output parts are missing or unexplained: {parts_directory}")
        digests = require_json_object(manifest.get("part_sha256"), f"{manifest_path} part_sha256")
        if digests.keys() != commits_by_part.keys():
            raise ValueError(f"Output part_sha256 keys differ from committed part names: {manifest_path}")
        for file_name, part_commits in commits_by_part.items():
            part_path = parts_directory / file_name
            digest = digests[file_name]
            if not isinstance(digest, str) or not job_manifest.SHA256_PATTERN.fullmatch(digest):
                raise ValueError(f"Invalid part_sha256 digest for Parquet part: {part_path}")
            receipt = parts_directory / f".{file_name}.sha256"
            if receipt in observed_parts:
                expected_digests[receipt] = hashlib.sha256(digest.encode("ascii")).hexdigest()
            validate_parquet_part(part_path, tuple(part_commits), execution_plan_hash, sample_count, policy)
            expected_digests[part_path] = digest
    observed_parquet = {path for path in files if path.suffix.lower() == ".parquet"}
    if observed_parquet != {path for path in expected_digests if path.suffix == ".parquet"}:
        raise ValueError("Output contains unexplained Parquet files.")
    identities = tuple(hash_output_file(path, output_root) for path in files)
    for path, identity in zip(files, identities, strict=True):
        if path in expected_digests and identity.sha256 != expected_digests[path]:
            if path.name == "run_manifest.json":
                raise ValueError(f"Output manifest changed during validation: {path}")
            raise ValueError(f"Parquet part or receipt differs from the native part_sha256 digest: {path}")
    if collect_output_files(output_root) != files:
        raise ValueError("Output file set changed during validation.")
    return identities
