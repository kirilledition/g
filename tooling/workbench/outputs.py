"""Validate completed native outputs before a Workbench attempt is published."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import stat
import struct
import typing
from dataclasses import dataclass
from pathlib import Path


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


def require_parquet() -> None:
    """Fail before a real attempt if the Parquet reader cannot be loaded."""
    try:
        importlib.import_module("pyarrow.parquet")
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "Output validation requires pyarrow.parquet. Install the Workbench tooling dependencies."
        ) from error


def require_json_object(value: object, context: str) -> dict[str, object]:
    """Read a JSON object without silently coercing malformed fields."""
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{context} must be a JSON object.")
    return typing.cast("dict[str, object]", value)


def read_json_object(path: Path) -> dict[str, object]:
    """Load a native manifest as a strictly structured JSON object."""
    try:
        value: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read output manifest {path}: {error}") from error
    return require_json_object(value, str(path))


def require_integer(value: object, context: str) -> int:
    """Require an actual JSON integer, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer.")
    return value


def has_info_filter(execution_plan: dict[str, object], manifest_path: Path) -> bool:
    """Allow reduced row counts only for the native Float64 INFO filter."""
    if "info_filter" not in execution_plan:
        return False
    policy = require_json_object(execution_plan["info_filter"], f"{manifest_path} info_filter")
    scope = policy.get("scope")
    if policy.get("policy") != "bgen_posterior_float64_v1" or scope not in ("joint", "per-phenotype"):
        raise ValueError(f"Output manifest has an unsupported info_filter policy or scope: {manifest_path}")
    if scope == "joint":
        fingerprint = policy.get("union_fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise ValueError(f"Output manifest lacks a joint info_filter union_fingerprint: {manifest_path}")
    minimum_info = policy.get("minimum_info")
    if not isinstance(minimum_info, str):
        raise ValueError(f"Output manifest lacks a decimal info_filter threshold: {manifest_path}")
    try:
        threshold = float(minimum_info)
    except ValueError as error:
        raise ValueError(f"Output manifest has an invalid info_filter threshold: {manifest_path}") from error
    if not 0 <= threshold <= 1 or policy.get("minimum_info_bits") != struct.pack(">d", threshold).hex():
        raise ValueError(f"Output manifest has an invalid or inconsistent info_filter threshold: {manifest_path}")
    return True


def read_chunk_commits(value: object, context: str, *, info_filter_enabled: bool) -> tuple[ChunkCommit, ...]:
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
        input_count = commit.variant_stop_index - commit.variant_start_index
        if (
            commit.chunk_identifier != commit.variant_start_index
            or commit.variant_start_index < 0
            or input_count <= 0
            or not 0 <= commit.row_count <= input_count
            or (not info_filter_enabled and commit.row_count != input_count)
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
    path: Path, expected_commits: tuple[ChunkCommit, ...], execution_plan_hash: str, *, info_filter_enabled: bool
) -> None:
    """Check framing, rows, chunk metadata and the phenotype's execution plan hash.

    PyArrow is imported only at the output-validation boundary. Planning and
    input preflight therefore remain usable without loading native libraries.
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

    import pyarrow as pa
    import pyarrow.parquet

    try:
        metadata = pyarrow.parquet.read_metadata(path)
    except (OSError, pa.ArrowException) as error:
        raise ValueError(f"Cannot read Parquet footer {path}: {error}") from error
    expected_rows = sum(commit.row_count for commit in expected_commits)
    if metadata.num_rows != expected_rows:
        raise ValueError(f"Parquet footer row count differs from committed rows: {path}")
    footer_metadata = metadata.metadata or {}
    commit_text = footer_metadata.get(b"g.output.chunk_commits")
    if commit_text is None:
        raise ValueError(f"Parquet footer is missing g.output.chunk_commits: {path}")
    try:
        footer_value: object = json.loads(commit_text)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Parquet footer has malformed chunk commits: {path}") from error
    footer_commits = read_chunk_commits(footer_value, str(path), info_filter_enabled=info_filter_enabled)
    if footer_commits != expected_commits:
        raise ValueError(f"Parquet footer chunk commits differ from the manifest: {path}")
    expected_hash = execution_plan_hash.encode("ascii")
    if footer_metadata.get(b"g.output.execution_plan_hash") != expected_hash:
        raise ValueError(f"Parquet footer has a missing or mismatched execution_plan_hash: {path}")
    if footer_metadata.get(b"g.output.info_filter_plan_hash") != (expected_hash if info_filter_enabled else None):
        raise ValueError(f"Parquet footer has a missing, unexpected or mismatched info_filter_plan_hash: {path}")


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


def validate_firth_policies(execution_plan: dict[str, object], manifest_path: Path) -> None:
    """Check the iteration policy for all approximate Firth runs and orientation for packed inputs."""
    mode = execution_plan.get("association_mode")
    if mode not in ("regenie2_linear", "regenie2_binary"):
        raise ValueError(f"Invalid association_mode: {manifest_path}")
    correction = require_json_object(execution_plan.get("binary_correction_plan"), "binary_correction_plan")
    method = correction.get("method")
    if method not in ("score_only", "firth_approximate"):
        raise ValueError(f"Invalid binary correction method: {manifest_path}")
    backend = require_json_object(execution_plan.get("association_backend"), "association_backend")
    genotype_format = backend.get("genotype_format")
    if genotype_format not in ("dosage", "packed8", "mixed") or backend.get("kind") != f"jax_{genotype_format}":
        raise ValueError(f"Invalid association_backend: {manifest_path}")
    policy = require_json_object(execution_plan.get("jax_policy"), "jax_policy")
    approximate_firth = mode == "regenie2_binary" and method == "firth_approximate"
    if approximate_firth:
        if policy.get("approximate_firth_pseudo_iteration_policy") != "dense_cap_sparse_half_v1":
            raise ValueError(f"Missing or incompatible approximate_firth_pseudo_iteration_policy: {manifest_path}")
    elif "approximate_firth_pseudo_iteration_policy" in policy:
        raise ValueError(f"Unexpected approximate_firth_pseudo_iteration_policy: {manifest_path}")
    if approximate_firth and genotype_format in ("packed8", "mixed"):
        if policy.get("binary_firth_packed8_policy") != "orient_numerator_before_float32_v1":
            raise ValueError(f"Missing or incompatible binary_firth_packed8_policy: {manifest_path}")
    elif "binary_firth_packed8_policy" in policy:
        raise ValueError(f"Unexpected binary_firth_packed8_policy: {manifest_path}")


def validate_completed_outputs(
    output_root: Path,
    phenotype_columns: tuple[str, ...],
    variant_count: int,
) -> tuple[OutputFile, ...]:
    """Require complete native results and return content identities for upload.

    Args:
        output_root: Attempt directory containing the native trait run directories.
        phenotype_columns: Exact phenotype names expected from this attempt.
        variant_count: Number of source variants expected in every phenotype output.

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
    require_parquet()
    files = collect_output_files(output_root)
    manifests = tuple(path for path in files if path.name == "run_manifest.json")
    if len(manifests) != len(phenotype_columns):
        raise ValueError("Output manifest count differs from the expected phenotype count.")
    observed_phenotypes: set[str] = set()
    referenced_parts: set[Path] = set()
    for manifest_path in manifests:
        manifest = read_json_object(manifest_path)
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
        if writer.get("parquet_part_binding") != "execution_plan_hash_v1":
            raise ValueError(f"Output manifest has a missing or unsupported parquet_part_binding: {manifest_path}")
        validate_firth_policies(execution_plan, manifest_path)
        execution_plan_hash = manifest.get("execution_plan_hash")
        if not isinstance(execution_plan_hash, str) or re.fullmatch(r"[0-9a-f]{64}", execution_plan_hash) is None:
            raise ValueError(f"Output manifest has a missing or invalid execution_plan_hash: {manifest_path}")
        info_filter_enabled = has_info_filter(execution_plan, manifest_path)
        observed_phenotypes.add(phenotype_name)
        commits = read_chunk_commits(
            manifest.get("committed_chunks"), str(manifest_path), info_filter_enabled=info_filter_enabled
        )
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
        if observed_parts != expected_parts:
            raise ValueError(f"Output parts are missing or unexplained: {parts_directory}")
        for file_name, part_commits in commits_by_part.items():
            part_path = parts_directory / file_name
            validate_parquet_part(
                part_path, tuple(part_commits), execution_plan_hash, info_filter_enabled=info_filter_enabled
            )
            referenced_parts.add(part_path)
    observed_parquet = {path for path in files if path.suffix.lower() == ".parquet"}
    if observed_parquet != referenced_parts:
        raise ValueError("Output contains unexplained Parquet files.")
    identities = tuple(hash_output_file(path, output_root) for path in files)
    if collect_output_files(output_root) != files:
        raise ValueError("Output file set changed during validation.")
    return identities
