"""Full chromosome 22 comparisons against upstream REGENIE outputs."""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import typing
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.dlpack
import pytest

import g._core
import g.backend.packed8_cache
import g.backend.transport
import tests.parity.harness
from tooling.common import native_artifacts

if typing.TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import polars as pl

    from g.backend import contracts
    from g.compute.common import compressed_genotype

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
DATA_DIRECTORY = Path(os.environ.get("GWAS_ENGINE_DATA_DIR", str(REPOSITORY_ROOT / "data")))
REQUIRE_DATA_ENVIRONMENT_VARIABLE = "G_REGENIE_PARITY_REQUIRE_DATA"
DEVICE_ENVIRONMENT_VARIABLE = "G_REGENIE_PARITY_DEVICE"
REPORT_DIRECTORY_ENVIRONMENT_VARIABLE = "G_REGENIE_PARITY_REPORT_DIRECTORY"
DEFAULT_REPORT_DIRECTORY = REPOSITORY_ROOT / "results" / "parity" / "qualification"
PARITY_METADATA = tests.parity.harness.load_golden_metadata()
QUANTITATIVE_WORKFLOW = PARITY_METADATA.workflow_by_identifier("quantitative_single_bgen_loco")
BINARY_SCORE_ONLY_WORKFLOW = PARITY_METADATA.workflow_by_identifier("binary_score_only")
BINARY_APPROXIMATE_FIRTH_WORKFLOW = PARITY_METADATA.workflow_by_identifier("binary_approximate_firth")

pytestmark = [pytest.mark.phase0_data, pytest.mark.phase1_parity]


@dataclass(frozen=True)
class WorkflowArtifacts:
    """Verified inputs, resolved fixture paths and the generated configuration."""

    input_sha256: dict[str, str]
    prediction_file_sha256: dict[str, str]
    prediction_paths: dict[str, Path]
    resolved_paths: tuple[Path, ...]
    config_sha256: str


@dataclass(frozen=True)
class OutputArtifacts:
    """Ordered native parts and run metadata captured before reading the tables."""

    parquet_sha256: dict[Path, str]
    metadata_sha256: dict[Path, str]


@dataclass(frozen=True)
class RegenieParityResults:
    """Materialized production and upstream result tables."""

    observed_results: pl.DataFrame
    baseline_results: pl.DataFrame
    output_root: Path
    config_path: Path
    inputs: WorkflowArtifacts
    outputs: OutputArtifacts
    reference_correction_summary: tests.parity.harness.RegenieCorrectionSummary | None


def metadata_string(options: dict[str, object], key: str) -> str:
    """Return one required string from workflow metadata."""
    return str(options[key])


def metadata_integer(options: dict[str, object], key: str) -> int:
    """Return one required integer from workflow metadata."""
    return int(typing.cast("int | str", options[key]))


def metadata_string_list(options: dict[str, object], key: str) -> tuple[str, ...]:
    """Return one required string sequence from workflow metadata."""
    return tuple(str(value) for value in typing.cast("list[object]", options[key]))


def toml_string(value: str | Path) -> str:
    """Encode a path or string as a TOML basic string."""
    return json.dumps(str(value))


def parity_data_is_required() -> bool:
    """Return whether a scheduled parity lane forbids missing-data skips."""
    return os.environ.get(REQUIRE_DATA_ENVIRONMENT_VARIABLE, "").lower() in {"1", "true", "yes"}


def configured_workflow_device(workflow: tests.parity.harness.GoldenWorkflow) -> str:
    """Return the environment-adjusted execution device for one workflow."""
    return os.environ.get(
        DEVICE_ENVIRONMENT_VARIABLE,
        metadata_string(workflow.g_cli_options, "device"),
    )


def workflow_input_paths(workflow: tests.parity.harness.GoldenWorkflow) -> dict[str, Path]:
    """Resolve every hashed workflow input from the configured data root."""
    return {
        option_name: DATA_DIRECTORY / metadata_string(workflow.g_cli_options, option_name)
        for option_name in tests.parity.harness.REQUIRED_INPUT_OPTION_NAMES
    }


def workflow_prediction_file_paths(workflow: tests.parity.harness.GoldenWorkflow) -> dict[str, Path]:
    """Resolve every prediction file referenced by the workflow's list."""
    prediction_list_path = workflow_input_paths(workflow)["prediction_list"]
    return tests.parity.harness.resolve_prediction_files(
        prediction_list_path,
        data_directory=DATA_DIRECTORY,
    )


def required_workflow_paths(workflow: tests.parity.harness.GoldenWorkflow) -> tuple[Path, ...]:
    """Return every local input and oracle artifact required by one workflow."""
    paths = (
        *workflow_input_paths(workflow).values(),
        DATA_DIRECTORY / workflow.expected_output_relative_path,
        DATA_DIRECTORY / workflow.expected_log_relative_path,
    )
    if workflow.identifier == BINARY_APPROXIMATE_FIRTH_WORKFLOW.identifier:
        return (*paths, DATA_DIRECTORY / BINARY_SCORE_ONLY_WORKFLOW.expected_output_relative_path)
    return paths


def require_or_skip_workflow_data(workflow: tests.parity.harness.GoldenWorkflow) -> None:
    """Skip an optional local run or fail a scheduled required-data run."""
    missing_paths = [path for path in required_workflow_paths(workflow) if not path.is_file()]
    if not missing_paths:
        try:
            workflow_prediction_file_paths(workflow)
        except AssertionError as error:
            message = f"Invalid external REGENIE prediction fixture for {workflow.identifier}:\n{error}"
            if parity_data_is_required():
                pytest.fail(message)
            pytest.skip(f"{message}\nSet {REQUIRE_DATA_ENVIRONMENT_VARIABLE}=1 in scheduled required-data lanes.")
        return
    missing_text = "\n".join(str(path) for path in missing_paths)
    message = f"Missing external REGENIE parity data for {workflow.identifier}:\n{missing_text}"
    if parity_data_is_required():
        pytest.fail(message)
    pytest.skip(f"{message}\nSet {REQUIRE_DATA_ENVIRONMENT_VARIABLE}=1 in scheduled required-data lanes.")


def assert_workflow_input_hashes(workflow: tests.parity.harness.GoldenWorkflow) -> dict[str, str]:
    """Verify and return hashes for every production workflow input."""
    observed_hashes: dict[str, str] = {}
    for option_name, input_path in workflow_input_paths(workflow).items():
        expected_sha256 = workflow.input_sha256[option_name]
        observed_sha256 = tests.parity.harness.sha256_file(input_path)
        if observed_sha256 != expected_sha256:
            raise AssertionError(
                f"SHA-256 mismatch for {option_name} input {input_path}: "
                f"expected {expected_sha256}, observed {observed_sha256}"
            )
        observed_hashes[option_name] = observed_sha256
    return observed_hashes


def assert_workflow_prediction_file_hashes(
    workflow: tests.parity.harness.GoldenWorkflow, prediction_file_paths: dict[str, Path]
) -> dict[str, str]:
    """Verify every prediction file referenced by the hashed list."""
    if set(prediction_file_paths) != set(workflow.prediction_file_sha256):
        raise AssertionError(f"Prediction-file manifest changed for {workflow.identifier}")
    observed_hashes: dict[str, str] = {}
    for relative_path, prediction_file_path in prediction_file_paths.items():
        expected_sha256 = workflow.prediction_file_sha256[relative_path]
        observed_sha256 = tests.parity.harness.sha256_file(prediction_file_path)
        if observed_sha256 != expected_sha256:
            raise AssertionError(
                f"SHA-256 mismatch for prediction file {prediction_file_path}: "
                f"expected {expected_sha256}, observed {observed_sha256}"
            )
        observed_hashes[relative_path] = observed_sha256
    return observed_hashes


def parse_and_validate_reference_corrections(
    workflow: tests.parity.harness.GoldenWorkflow,
    log_path: Path,
) -> tests.parity.harness.RegenieCorrectionSummary | None:
    """Parse the pinned log and require metadata to describe its counts."""
    summary = tests.parity.harness.parse_regenie_correction_summary(log_path)
    expected_count = workflow.expected_correction_count
    expected_failure_count = workflow.expected_correction_failure_count
    if (expected_count is None) != (expected_failure_count is None):
        raise AssertionError(f"Incomplete correction-count metadata for {workflow.identifier}")
    if expected_count is None:
        if summary is not None:
            raise AssertionError(f"Unexpected Firth correction summary for {workflow.identifier}")
        return None
    if summary is None:
        raise AssertionError(f"Pinned REGENIE log has no correction summary for {workflow.identifier}")
    if summary.correction_count != expected_count:
        raise AssertionError(
            f"Pinned REGENIE correction count changed for {workflow.identifier}: "
            f"{summary.correction_count} != {expected_count}"
        )
    if summary.correction_failure_count != expected_failure_count:
        raise AssertionError(
            f"Pinned REGENIE correction failure count changed for {workflow.identifier}: "
            f"{summary.correction_failure_count} != {expected_failure_count}"
        )
    return summary


def write_native_cli_config(
    workflow: tests.parity.harness.GoldenWorkflow,
    *,
    output_root: Path,
    jax_cache_directory: Path,
) -> Path:
    """Write one supported native CLI configuration for full parity."""
    options = workflow.g_cli_options
    trait_type = metadata_string(options, "trait_type")
    phenotype_columns = toml_string(metadata_string(options, "phenotype_column"))
    covariate_columns = ", ".join(toml_string(value) for value in metadata_string_list(options, "covariate_columns"))
    configured_device = configured_workflow_device(workflow)
    lines = [
        "[input]",
        f"bgen = {toml_string(DATA_DIRECTORY / metadata_string(options, 'bgen'))}",
        f"sample = {toml_string(DATA_DIRECTORY / metadata_string(options, 'sample'))}",
        f"pheno_file = {toml_string(DATA_DIRECTORY / metadata_string(options, 'phenotype_file'))}",
        f"pheno_columns = [{phenotype_columns}]",
        f"covar_file = {toml_string(DATA_DIRECTORY / metadata_string(options, 'covariate_file'))}",
        f"covar_columns = [{covariate_columns}]",
        f"pred = {toml_string(DATA_DIRECTORY / metadata_string(options, 'prediction_list'))}",
        "",
        "[trait]",
        f"trait_type = {toml_string(trait_type)}",
        f"bsize = {metadata_integer(options, 'chunk_size')}",
        "",
    ]
    if trait_type == "binary":
        fallback_method = metadata_string(options, "binary_fallback_method")
        lines.extend(["[binary]", f"fallback_method = {toml_string(fallback_method)}"])
        if fallback_method == "firth_approximate":
            lines.append(f"p_threshold = {tests.parity.harness.FIRTH_P_VALUE_THRESHOLD}")
        lines.extend(["firth_se = false", ""])
    lines.extend(
        [
            "[compute]",
            f"device = {toml_string(configured_device)}",
            "firth_batch_size = 512",
            "firth_candidate_capacity = 1024",
            f"jax_cache_dir = {toml_string(jax_cache_directory)}",
            "",
            "[output]",
            f"out = {toml_string(output_root)}",
            f"output_run_directory = {toml_string(output_root)}",
            f"writer_threads = {metadata_integer(options, 'writer_thread_count')}",
            "resume = false",
            "",
            "[diagnostics]",
            'telemetry = "off"',
            "",
        ]
    )
    config_path = output_root.with_suffix(".toml")
    config_path.write_text("\n".join(lines), encoding="utf-8")
    return config_path


def assert_firth_score_inputs(workflow: tests.parity.harness.GoldenWorkflow) -> None:
    """Verify the paired score-only oracle and its Step 1 inputs before the Firth scan."""
    scores = BINARY_SCORE_ONLY_WORKFLOW
    assert workflow.input_sha256 == scores.input_sha256, "Score-only and Firth input hashes differ"
    assert workflow.prediction_file_sha256 == scores.prediction_file_sha256, "Score-only and Firth LOCO hashes differ"
    for option in ("trait_type", "phenotype_column", "covariate_columns"):
        assert workflow.g_cli_options[option] == scores.g_cli_options[option], f"Score-only and Firth {option} differ"
    tests.parity.harness.assert_file_sha256(
        DATA_DIRECTORY / scores.expected_output_relative_path, scores.expected_output_sha256
    )


def snapshot_workflow_artifacts(workflow: tests.parity.harness.GoldenWorkflow, config_path: Path) -> WorkflowArtifacts:
    """Check pinned inputs, LOCO members and every oracle used for this model."""
    observed_input_sha256 = assert_workflow_input_hashes(workflow)
    prediction_paths = workflow_prediction_file_paths(workflow)
    observed_prediction_file_sha256 = assert_workflow_prediction_file_hashes(workflow, prediction_paths)
    baseline_path = DATA_DIRECTORY / workflow.expected_output_relative_path
    baseline_log_path = DATA_DIRECTORY / workflow.expected_log_relative_path
    tests.parity.harness.assert_file_sha256(baseline_path, workflow.expected_output_sha256)
    tests.parity.harness.assert_file_sha256(baseline_log_path, workflow.expected_log_sha256)
    if workflow.identifier == BINARY_APPROXIMATE_FIRTH_WORKFLOW.identifier:
        assert_firth_score_inputs(workflow)

    return WorkflowArtifacts(
        input_sha256=observed_input_sha256,
        prediction_file_sha256=observed_prediction_file_sha256,
        prediction_paths=prediction_paths,
        resolved_paths=tuple(path.resolve(strict=True) for path in (*required_workflow_paths(workflow), config_path)),
        config_sha256=tests.parity.harness.sha256_file(config_path),
    )


def snapshot_output_artifacts(output_root: Path) -> OutputArtifacts:
    """Capture the exact files used by the reader and the qualification report."""
    if output_root.is_symlink():
        raise AssertionError(f"Unexpected symlink at parity output root: {output_root}")
    parquet_paths = tests.parity.harness.direct_parquet_paths(output_root)
    run_directory = parquet_paths[0].parent.parent
    required_run_metadata_paths = (run_directory / "run_manifest.json", run_directory / "effective_config.toml")
    missing_run_metadata_paths = [path for path in required_run_metadata_paths if not path.is_file()]
    if missing_run_metadata_paths:
        missing_text = ", ".join(str(path) for path in missing_run_metadata_paths)
        raise AssertionError(f"Completed parity run is missing metadata files: {missing_text}")
    run_metadata_paths = tuple(sorted(path for path in run_directory.iterdir() if path.is_file()))
    resolved_root = output_root.resolve(strict=True)
    for path in (*parquet_paths, *run_metadata_paths):
        if path.resolve(strict=True) != resolved_root / path.relative_to(output_root):
            raise AssertionError(f"Unexpected symlink in parity output: {path}")
    return OutputArtifacts(
        parquet_sha256={path: tests.parity.harness.sha256_file(path) for path in parquet_paths},
        metadata_sha256={path: tests.parity.harness.sha256_file(path) for path in run_metadata_paths},
    )


def assert_artifacts_unchanged(
    workflow: tests.parity.harness.GoldenWorkflow, parity_results: RegenieParityResults
) -> None:
    """Reject changed paths, files or contents before accepting a comparison."""
    try:
        if snapshot_workflow_artifacts(workflow, parity_results.config_path) != parity_results.inputs:
            raise AssertionError("Input paths or configuration changed")
        if snapshot_output_artifacts(parity_results.output_root) != parity_results.outputs:
            raise AssertionError("Native output files changed")
    except (AssertionError, OSError) as error:
        raise AssertionError(f"Artifacts changed during qualification for {workflow.identifier}: {error}") from error


def run_workflow(
    workflow: tests.parity.harness.GoldenWorkflow,
    tmp_path_factory: pytest.TempPathFactory,
    *,
    jax_cache_directory: Path,
) -> RegenieParityResults:
    """Run one full production workflow and load its upstream oracle."""
    require_or_skip_workflow_data(workflow)
    temporary_directory = tmp_path_factory.mktemp(workflow.identifier)
    output_root = temporary_directory / "output"
    config_path = write_native_cli_config(
        workflow,
        output_root=output_root,
        jax_cache_directory=jax_cache_directory,
    )
    inputs = snapshot_workflow_artifacts(workflow, config_path)
    reference_correction_summary = parse_and_validate_reference_corrections(
        workflow, DATA_DIRECTORY / workflow.expected_log_relative_path
    )
    native_result = g._core.cli.run(["regenie", "--config", str(config_path)])
    if native_result.exit_code != 0:
        native_output = "".join((*native_result.stderr_chunks, *native_result.stdout_chunks))
        raise AssertionError(f"Native CLI parity run failed for {workflow.identifier}:\n{native_output}")

    outputs = snapshot_output_artifacts(output_root)
    return RegenieParityResults(
        observed_results=tests.parity.harness.read_parquet_parts(tuple(outputs.parquet_sha256)),
        baseline_results=tests.parity.harness.read_regenie_table(
            DATA_DIRECTORY / workflow.expected_output_relative_path
        ),
        output_root=output_root,
        config_path=config_path,
        inputs=inputs,
        outputs=outputs,
        reference_correction_summary=reference_correction_summary,
    )


def assert_external_result_contract(
    workflow: tests.parity.harness.GoldenWorkflow,
    parity_results: RegenieParityResults,
) -> tuple[tests.parity.harness.StatisticComparison, ...]:
    """Require numerical, validity-mask, identity, and classification parity."""
    tests.parity.harness.assert_variant_key_order_match(
        parity_results.observed_results,
        parity_results.baseline_results,
        expected_row_count=workflow.expected_row_count,
    )
    tests_applied = parity_results.baseline_results.get_column("TEST")
    assert not tests_applied.null_count() and (tests_applied == "ADD").all(), "Expected only additive tests"
    reference_failed = tests.parity.harness.upstream_failure_mask(parity_results.baseline_results)
    observed_failed = parity_results.observed_results.get_column("CORRECTION_STATUS") == "failed"
    assert not observed_failed.null_count() and (observed_failed == reference_failed).all(), "Failure locations differ"
    assert not reference_failed.any(), "Pinned references require zero test failures"
    counts = parity_results.baseline_results.get_column("N")
    assert not counts.null_count() and (counts > 0).all(), "N must be positive"
    comparisons: list[tests.parity.harness.StatisticComparison] = []
    for tolerance in workflow.tolerances:
        comparisons.append(
            tests.parity.harness.assert_statistic_columns_match(
                parity_results.observed_results,
                parity_results.baseline_results,
                tolerance=tolerance,
                expected_row_count=workflow.expected_row_count,
            )
        )
    tests.parity.harness.assert_exact_column_match(
        parity_results.observed_results,
        parity_results.baseline_results,
        observed_column="N",
        baseline_column="N",
        expected_row_count=workflow.expected_row_count,
    )
    tests.parity.harness.assert_significance_classifications_match(
        parity_results.observed_results,
        parity_results.baseline_results,
        expected_row_count=workflow.expected_row_count,
    )
    return tuple(comparisons)


def summarize_observed_corrections(observed_results: pl.DataFrame) -> tests.parity.harness.RegenieCorrectionSummary:
    """Count approximate-Firth corrections and failures in production output."""
    firth_mask = observed_results.get_column("CORRECTION_METHOD") == "firth_approximate"
    failed_mask = observed_results.get_column("CORRECTION_STATUS") == "failed"
    return tests.parity.harness.RegenieCorrectionSummary(
        correction_count=int(firth_mask.sum()),
        correction_failure_count=int((firth_mask & failed_mask).sum()),
    )


def assert_correction_contract(
    observed_results: pl.DataFrame,
    reference_summary: tests.parity.harness.RegenieCorrectionSummary | None,
) -> tests.parity.harness.RegenieCorrectionSummary:
    """Require correction labels to match upstream aggregate decisions exactly."""
    observed_pairs = observed_results.select("CORRECTION_METHOD", "CORRECTION_STATUS")
    allowed_pairs = {
        ("score", "success"),
        ("score", "failed"),
        ("firth_approximate", "success"),
        ("firth_approximate", "failed"),
    }
    assert set(observed_pairs.iter_rows()) <= allowed_pairs

    firth_mask = observed_results.get_column("CORRECTION_METHOD") == "firth_approximate"
    failed_mask = observed_results.get_column("CORRECTION_STATUS") == "failed"
    observed_summary = summarize_observed_corrections(observed_results)
    assert not ((~firth_mask) & failed_mask).any()
    reference_correction_count = 0 if reference_summary is None else reference_summary.correction_count
    reference_failure_count = 0 if reference_summary is None else reference_summary.correction_failure_count
    assert observed_summary.correction_count == reference_correction_count
    assert observed_summary.correction_failure_count == reference_failure_count
    return observed_summary


def sha256_bytes(payload: bytes) -> str:
    """Return the SHA-256 digest of an in-memory evidence payload."""
    return hashlib.sha256(payload).hexdigest()


def git_output(*arguments: str) -> bytes:
    """Return bytes emitted by one read-only repository query."""
    completed_process = subprocess.run(
        ["git", *arguments],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
    )
    return completed_process.stdout


def correction_summary_payload(
    summary: tests.parity.harness.RegenieCorrectionSummary | None,
) -> dict[str, object]:
    """Serialize an optional correction summary."""
    return {
        "summary_present": summary is not None,
        "correction_count": 0 if summary is None else summary.correction_count,
        "correction_failure_count": 0 if summary is None else summary.correction_failure_count,
    }


def qualification_report_directory() -> Path:
    """Resolve the ignored directory for persistent parity evidence."""
    configured_directory = Path(
        os.environ.get(
            REPORT_DIRECTORY_ENVIRONMENT_VARIABLE,
            str(DEFAULT_REPORT_DIRECTORY),
        )
    )
    if configured_directory.is_absolute():
        return configured_directory
    return REPOSITORY_ROOT / configured_directory


def write_qualification_report(
    workflow: tests.parity.harness.GoldenWorkflow,
    parity_results: RegenieParityResults,
    comparisons: tuple[tests.parity.harness.StatisticComparison, ...],
    observed_correction_summary: tests.parity.harness.RegenieCorrectionSummary,
    *,
    qualification_passed: bool,
    qualification_failure: str | None,
    firth_candidates: dict[str, object] | None = None,
) -> Path:
    """Write ignored provenance and numerical evidence for a completed run."""
    native_library_value = g._core.__file__
    if native_library_value is None:
        raise AssertionError("The loaded native extension has no filesystem path")
    native_library_path = Path(native_library_value)
    input_paths = workflow_input_paths(workflow)
    prediction_file_paths = parity_results.inputs.prediction_paths
    configured_tolerances = {
        tolerance.observed_column: tolerance.absolute_tolerance for tolerance in workflow.tolerances
    }
    git_status = git_output("status", "--short")
    git_diff = git_output("diff", "--binary", "HEAD")
    generated_at = datetime.datetime.now(datetime.UTC)
    report_payload: dict[str, object] = {
        "schema_version": 2,
        "generated_at_utc": generated_at.isoformat(),
        "workflow": {
            "identifier": workflow.identifier,
            "gate_status": workflow.gate_status.value,
            "regenie_version": workflow.regenie_version,
        },
        "qualification": {
            "passed": qualification_passed,
            "failure": qualification_failure,
        },
        "source": {
            "git_commit": git_output("rev-parse", "HEAD").decode("utf-8").strip(),
            "working_tree_dirty": bool(git_status),
            "git_status_sha256": sha256_bytes(git_status),
            "git_diff_sha256": sha256_bytes(git_diff),
            "native_library_path": str(native_library_path),
            "native_library_sha256": native_artifacts.file_digest(native_library_path).sha256,
            "cargo_lock_sha256": tests.parity.harness.sha256_file(REPOSITORY_ROOT / "Cargo.lock"),
            "uv_lock_sha256": tests.parity.harness.sha256_file(REPOSITORY_ROOT / "uv.lock"),
        },
        "runtime": {
            "jax_version": importlib.metadata.version("jax"),
            "jaxlib_version": importlib.metadata.version("jaxlib"),
            "configured_device": configured_workflow_device(workflow),
            "jax_platforms_environment": os.environ.get("JAX_PLATFORMS"),
        },
        "configuration": {
            "metadata_options": workflow.g_cli_options,
            "toml_path": str(parity_results.config_path),
            "toml_sha256": parity_results.inputs.config_sha256,
        },
        "inputs": {
            option_name: {
                "path": str(input_paths[option_name]),
                "sha256": parity_results.inputs.input_sha256[option_name],
            }
            for option_name in tests.parity.harness.REQUIRED_INPUT_OPTION_NAMES
        },
        "prediction_files": {
            relative_path: {
                "path": str(prediction_file_paths[relative_path]),
                "sha256": parity_results.inputs.prediction_file_sha256[relative_path],
            }
            for relative_path in sorted(prediction_file_paths)
        },
        "reference": {
            "output_path": str(DATA_DIRECTORY / workflow.expected_output_relative_path),
            "output_sha256": workflow.expected_output_sha256,
            "log_path": str(DATA_DIRECTORY / workflow.expected_log_relative_path),
            "log_sha256": workflow.expected_log_sha256,
            "corrections": correction_summary_payload(parity_results.reference_correction_summary),
            "firth_candidates": firth_candidates,
        },
        "output": {
            "root": str(parity_results.output_root),
            "row_count": parity_results.observed_results.height,
            "column_order": parity_results.observed_results.columns,
            "schema": {
                column_name: str(data_type) for column_name, data_type in parity_results.observed_results.schema.items()
            },
            "parquet_dataset_sha256": tests.parity.harness.sha256_file_set(
                parity_results.outputs.parquet_sha256,
                root=parity_results.output_root,
            ),
            "parquet_files": [
                {
                    "relative_path": parquet_path.relative_to(parity_results.output_root).as_posix(),
                    "sha256": file_hash,
                }
                for parquet_path, file_hash in parity_results.outputs.parquet_sha256.items()
            ],
            "run_metadata_files": [
                {
                    "relative_path": metadata_path.relative_to(parity_results.output_root).as_posix(),
                    "sha256": file_hash,
                }
                for metadata_path, file_hash in parity_results.outputs.metadata_sha256.items()
            ],
            "corrections": correction_summary_payload(observed_correction_summary),
        },
        "statistics": [
            {
                "observed_column": comparison.observed_column,
                "reference_column": comparison.baseline_column,
                "row_count": comparison.row_count,
                "finite_pairs": comparison.finite_pairs,
                "nonfinite_masks": comparison.nonfinite_masks,
                "maximum_absolute_difference": comparison.maximum_absolute_difference,
                "absolute_tolerance": configured_tolerances[comparison.observed_column],
            }
            for comparison in comparisons
        ],
    }
    assert_artifacts_unchanged(workflow, parity_results)
    workflow_report_directory = qualification_report_directory() / workflow.identifier
    workflow_report_directory.mkdir(parents=True, exist_ok=True)
    timestamp = generated_at.strftime("%Y%m%dT%H%M%S.%fZ")
    report_path = workflow_report_directory / f"{timestamp}_{os.getpid()}.json"
    report_path.write_text(
        f"{json.dumps(report_payload, indent=2, sort_keys=True)}\n",
        encoding="utf-8",
    )
    return report_path


def assert_and_record_workflow_qualification(
    workflow: tests.parity.harness.GoldenWorkflow,
    parity_results: RegenieParityResults,
) -> Path:
    """Apply external contracts and persist evidence from a completed run."""
    comparisons: tuple[tests.parity.harness.StatisticComparison, ...] = ()
    firth_candidates: dict[str, object] | None = None
    try:
        comparisons = assert_external_result_contract(workflow, parity_results)
        observed_correction_summary = assert_correction_contract(
            parity_results.observed_results,
            parity_results.reference_correction_summary,
        )
        if workflow.identifier == BINARY_APPROXIMATE_FIRTH_WORKFLOW.identifier:
            score_path = DATA_DIRECTORY / BINARY_SCORE_ONLY_WORKFLOW.expected_output_relative_path
            candidates = tests.parity.harness.compare_firth_candidates(
                parity_results.observed_results,
                tests.parity.harness.read_regenie_table(score_path),
            )
            ambiguous = int(candidates.get_column("ambiguous_candidate").sum())
            mismatches = int(candidates.get_column("candidate_mismatch").sum())
            firth_candidates = {
                "score_output_path": str(score_path),
                "score_output_sha256": BINARY_SCORE_ONLY_WORKFLOW.expected_output_sha256,
                "p_threshold": tests.parity.harness.FIRTH_P_VALUE_THRESHOLD,
                "checked": candidates.height - ambiguous,
                "ambiguous": ambiguous,
                "mismatched": mismatches,
            }
            assert ambiguous < candidates.height, "No unambiguous score-only Firth candidates to compare"
            assert not mismatches, f"Firth candidates differ on {mismatches} unambiguous keys"
    except AssertionError as error:
        original_traceback = error.__traceback__
        try:
            if not comparisons:
                available_comparisons: list[tests.parity.harness.StatisticComparison] = []
                for tolerance in workflow.tolerances:
                    try:
                        comparison = tests.parity.harness.measure_statistic_columns(
                            parity_results.observed_results,
                            parity_results.baseline_results,
                            tolerance=tolerance,
                            expected_row_count=workflow.expected_row_count,
                        )
                    except AssertionError:
                        continue
                    available_comparisons.append(comparison)
                comparisons = tuple(available_comparisons)
            observed_correction_summary = summarize_observed_corrections(parity_results.observed_results)
            write_qualification_report(
                workflow,
                parity_results,
                comparisons,
                observed_correction_summary,
                qualification_passed=False,
                qualification_failure=str(error),
                firth_candidates=firth_candidates,
            )
        finally:
            raise error.with_traceback(original_traceback) from None
    return write_qualification_report(
        workflow,
        parity_results,
        comparisons,
        observed_correction_summary,
        qualification_passed=True,
        qualification_failure=None,
        firth_candidates=firth_candidates,
    )


@pytest.fixture(scope="module")
def parity_jax_cache_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the sole explicit JAX cache path used by this Python process."""
    return tmp_path_factory.mktemp("parity-jax-cache")


@pytest.fixture(scope="module")
def quantitative_parity_results(
    tmp_path_factory: pytest.TempPathFactory,
    parity_jax_cache_directory: Path,
) -> RegenieParityResults:
    """Run the full quantitative external-oracle workflow once."""
    return run_workflow(
        QUANTITATIVE_WORKFLOW,
        tmp_path_factory,
        jax_cache_directory=parity_jax_cache_directory,
    )


@pytest.fixture(scope="module")
def binary_score_only_parity_results(
    tmp_path_factory: pytest.TempPathFactory,
    parity_jax_cache_directory: Path,
) -> RegenieParityResults:
    """Run the full binary score-only external-oracle workflow once."""
    return run_workflow(
        BINARY_SCORE_ONLY_WORKFLOW,
        tmp_path_factory,
        jax_cache_directory=parity_jax_cache_directory,
    )


@pytest.fixture(scope="module")
def binary_approximate_firth_parity_results(
    tmp_path_factory: pytest.TempPathFactory,
    parity_jax_cache_directory: Path,
) -> RegenieParityResults:
    """Run the full binary approximate-Firth external-oracle workflow once."""
    return run_workflow(
        BINARY_APPROXIMATE_FIRTH_WORKFLOW,
        tmp_path_factory,
        jax_cache_directory=parity_jax_cache_directory,
    )


@pytest.mark.parity_blocking
def test_quantitative_full_chr22_matches_upstream_regenie(
    quantitative_parity_results: RegenieParityResults,
) -> None:
    """Compare every quantitative chr22 row with upstream REGENIE v4.1."""
    assert_and_record_workflow_qualification(QUANTITATIVE_WORKFLOW, quantitative_parity_results)


@pytest.mark.parity_blocking
def test_binary_score_only_full_chr22_matches_upstream_regenie(
    binary_score_only_parity_results: RegenieParityResults,
) -> None:
    """Compare every binary score-only chr22 row with upstream REGENIE v4.1."""
    assert_and_record_workflow_qualification(BINARY_SCORE_ONLY_WORKFLOW, binary_score_only_parity_results)


@pytest.mark.parity_blocking
def test_binary_approximate_firth_full_chr22_matches_upstream_regenie(
    binary_approximate_firth_parity_results: RegenieParityResults,
) -> None:
    """Compare every binary approximate-Firth chr22 row with upstream REGENIE v4.1."""
    assert_and_record_workflow_qualification(
        BINARY_APPROXIMATE_FIRTH_WORKFLOW,
        binary_approximate_firth_parity_results,
    )


@pytest.fixture(scope="module")
def packed8_workflows(
    binary_score_only_parity_results: RegenieParityResults,
    quantitative_parity_results: RegenieParityResults,
    binary_approximate_firth_parity_results: RegenieParityResults,
) -> list[tuple[tests.parity.harness.GoldenWorkflow, RegenieParityResults]]:
    """Pair each chr22 workflow with its ordinary output in the same process."""
    return [
        (BINARY_SCORE_ONLY_WORKFLOW, binary_score_only_parity_results),
        (QUANTITATIVE_WORKFLOW, quantitative_parity_results),
        (BINARY_APPROXIMATE_FIRTH_WORKFLOW, binary_approximate_firth_parity_results),
    ]


def assert_repeated_scan_matches(
    workflow: tests.parity.harness.GoldenWorkflow,
    ordinary: RegenieParityResults,
    directory: Path,
    jax_cache_directory: Path,
) -> None:
    """Compare the schema and every ordered output row, including correction decisions."""
    output_root = directory / workflow.identifier
    config_path = write_native_cli_config(workflow, output_root=output_root, jax_cache_directory=jax_cache_directory)
    result = g._core.cli.run(["regenie", "--config", str(config_path)])
    assert result.exit_code == 0, result.stderr_chunks
    observed = tests.parity.harness.read_direct_parquet_dataset(output_root)
    assert observed.schema == ordinary.observed_results.schema
    assert observed.equals(ordinary.observed_results)


@pytest.mark.skipif(
    os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_PACKED8") != "1"
    or configured_workflow_device(QUANTITATIVE_WORKFLOW) != "gpu",
    reason="Requires a CUDA packed8 parity run.",
)
def test_hardcall_packed8_preserves_all_three_workflows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parity_jax_cache_directory: Path,
    packed8_workflows: list[tuple[tests.parity.harness.GoldenWorkflow, RegenieParityResults]],
) -> None:
    """Require two-bit delivery for every full block and the partial chr22 tail."""
    directory = tmp_path / "hardcalls"
    monkeypatch.setenv("GWAS_ENGINE_HARDCALL_CACHE_DIR", str(directory))
    original = g.backend.transport.BackendTransport.transfer_hardcalls
    transferred_rows: list[int] = []

    def observe_transfer(
        backend: g.backend.transport.BackendTransport,
        words: npt.NDArray[np.uint32],
        sample_count: int,
        compute_variant_count: int,
    ) -> g.backend.transport.HardcallUpload:
        assert not words.flags.writeable
        transferred_rows.append(words.shape[0])
        return original(backend, words, sample_count, compute_variant_count)

    monkeypatch.setattr(g.backend.transport.BackendTransport, "transfer_hardcalls", observe_transfer)
    # The ordinary scans started index observation. Allow publication even
    # on a filesystem that only records change times to the nearest second.
    time.sleep(2.1)
    for workflow, ordinary in packed8_workflows:
        transferred_rows.clear()
        assert_repeated_scan_matches(workflow, ordinary, tmp_path, parity_jax_cache_directory)
        width = metadata_integer(workflow.g_cli_options, "chunk_size")
        rows = workflow.expected_row_count
        assert transferred_rows == [min(width, rows - start) for start in range(0, rows, width)]
    assert len(list(directory.glob("*.hardcall"))) == 1


@pytest.mark.skipif(
    os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_PACKED8") != "1"
    or configured_workflow_device(QUANTITATIVE_WORKFLOW) != "gpu",
    reason="Requires a CUDA packed8 parity run.",
)
def test_resident_packed8_preserves_all_three_workflows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parity_jax_cache_directory: Path,
    packed8_workflows: list[tuple[tests.parity.harness.GoldenWorkflow, RegenieParityResults]],
) -> None:
    """Mix prepared and streamed blocks in one scan and compare every ordered row."""
    reused_columns = 0
    original_materialize = g.backend.transport.BackendTransport.materialize_batch

    def observe_columns(
        result: contracts.DeviceAssociationBatch,
        active: npt.NDArray[np.int32] | None,
        width: int,
    ) -> contracts.HostMaterializedAssociationBatch:
        nonlocal reused_columns
        host = original_materialize(result, active, width)
        if result.raw_packed8_statistics is None:
            assert host.raw_packed8_statistics is None
            reused_columns += 1
        return host

    monkeypatch.setattr(g.backend.transport.BackendTransport, "materialize_batch", staticmethod(observe_columns))
    # Only a complete block fits. Its statistics were already checked by
    # Rust on the first successful scan, even before index publication.
    monkeypatch.setattr(
        g.backend.packed8_cache, "valid_statistics", lambda _: pytest.fail("rechecked a confirmed full block")
    )
    with g.backend.packed8_cache.resident_packed8(maximum_bytes=128 * 1024**2) as cache:
        for index, (workflow, ordinary) in enumerate(packed8_workflows):
            previous_prepared = cache.prepared_hits
            previous_columns = reused_columns
            assert_repeated_scan_matches(workflow, ordinary, tmp_path, parity_jax_cache_directory)
            assert cache.hits == index
            if index == 0:
                # Allow the native index probation period to elapse even on a
                # fast host. The second scan can then promote byte-checked data.
                time.sleep(2.1)
            if index == 2:
                assert cache.prepared_hits == previous_prepared + 1
                assert reused_columns == previous_columns + 1
    assert cache.resident_bytes == 0


@pytest.mark.skipif(
    os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_PACKED8") != "1"
    or configured_workflow_device(BINARY_SCORE_ONLY_WORKFLOW) != "gpu",
    reason="Requires a CUDA packed8 parity run.",
)
def test_resident_packed8_rejects_a_failed_native_fill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parity_jax_cache_directory: Path,
    binary_score_only_parity_results: RegenieParityResults,
) -> None:
    """An error after decode must leave the failed block subject to validation on retry."""
    original = g.backend.transport.CompressedUpload.decode

    def corrupt_status(
        upload: g.backend.transport.CompressedUpload,
        *,
        retain_imputed_dosage_square_sum: bool,
        collect_sparse_candidate_mask: bool,
    ) -> compressed_genotype.DecodedPacked8DeflateBatch:
        decoded = original(
            upload,
            retain_imputed_dosage_square_sum=retain_imputed_dosage_square_sum,
            collect_sparse_candidate_mask=collect_sparse_candidate_mask,
        )
        if upload.reservation is None:
            return decoded
        statistics = decoded.raw_packed8_statistics
        invalid = dataclasses.replace(statistics, statuses=statistics.statuses.at[0].set(1))
        return dataclasses.replace(decoded, raw_packed8_statistics=invalid)

    def run_scan(name: str) -> g._core.cli.NativeCliRunResult:
        config_path = write_native_cli_config(
            BINARY_SCORE_ONLY_WORKFLOW, output_root=tmp_path / name, jax_cache_directory=parity_jax_cache_directory
        )
        return g._core.cli.run(["regenie", "--config", str(config_path)])

    with g.backend.packed8_cache.resident_packed8(maximum_bytes=128 * 1024**2) as cache:
        with monkeypatch.context() as decoder:
            decoder.setattr(g.backend.transport.CompressedUpload, "decode", corrupt_status)
            failed = run_scan("failed")
        assert failed.exit_code != 0
        assert "status 0x00000001" in "".join(failed.stderr_chunks)
        assert cache.resident_bytes > 0
        retry = run_scan("retry")
        assert retry.exit_code == 0, retry.stderr_chunks
        assert cache.hits == 0
        observed = tests.parity.harness.read_direct_parquet_dataset(tmp_path / "retry")
        assert observed.equals(binary_score_only_parity_results.observed_results)


@pytest.mark.skipif(
    sys.platform != "linux"
    or os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_PACKED8") != "1"
    or configured_workflow_device(BINARY_APPROXIMATE_FIRTH_WORKFLOW) != "gpu",
    reason="Requires a Linux CUDA packed8 Firth parity run.",
)
def test_scheduled_packed8_firth_recovers_failed_export_and_retains_slabs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parity_jax_cache_directory: Path,
    binary_approximate_firth_parity_results: RegenieParityResults,
) -> None:
    """Exercise unconsumed capsules, full-pool fallback and leases outliving the backend."""
    devices = jax.local_devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        pytest.skip("Native slab upload requires one visible GPU.")

    class SlabExport(typing.Protocol):
        def __dlpack__(self, *, stream: int | None) -> object: ...

    def run_scan(name: str) -> g._core.cli.NativeCliRunResult:
        config_path = write_native_cli_config(
            BINARY_APPROXIMATE_FIRTH_WORKFLOW,
            output_root=tmp_path / name,
            jax_cache_directory=parity_jax_cache_directory,
        )
        return g._core.cli.run(["regenie", "--config", str(config_path)])

    def reject_import(slab: SlabExport, *, copy: bool) -> typing.Never:
        assert not copy
        capsule = slab.__dlpack__(stream=None)
        with pytest.raises(RuntimeError, match="already exported"):
            slab.__dlpack__(stream=None)
        # The capsule still owns the lease because no consumer took it.
        del capsule
        raise RuntimeError("injected unconsumed slab")

    with monkeypatch.context() as rejected:
        rejected.setattr(jax.dlpack, "from_dlpack", reject_import)
        failed = run_scan("failed-export")
    assert failed.exit_code != 0
    assert "injected unconsumed slab" in "".join(failed.stderr_chunks)

    original_import = jax.dlpack.from_dlpack
    retained: list[jax.Array] = []
    digests: list[bytes] = []

    def retain_import(slab: SlabExport, *, copy: bool) -> jax.Array:
        assert not copy
        array = original_import(slab, copy=False)
        retained.append(array)
        digests.append(hashlib.sha256(array.copy().tobytes()).digest())
        return array

    try:
        with monkeypatch.context() as retained_imports:
            retained_imports.setattr(jax.dlpack, "from_dlpack", retain_import)
            retry = run_scan("retained-slabs")
        assert retry.exit_code == 0, retry.stderr_chunks
        # All four slot leases are still live. Later chunks must use JAX transfers.
        assert len(retained) == 4
        workflow = BINARY_APPROXIMATE_FIRTH_WORKFLOW
        assert workflow.expected_row_count > len(retained) * metadata_integer(workflow.g_cli_options, "chunk_size")
        observed = tests.parity.harness.read_direct_parquet_dataset(tmp_path / "retained-slabs")
        assert observed.equals(binary_approximate_firth_parity_results.observed_results)
        # Read fresh device copies after backend teardown, bypassing any cached host values.
        assert [hashlib.sha256(array.copy().tobytes()).digest() for array in retained] == digests
    finally:
        retained.clear()

    # The earlier scans started observation even when this test runs alone.
    # Keep one full block resident and force both native and fallback transfers
    # on the suffix after an interrupted upload.
    time.sleep(2.1)
    digests.clear()
    with g.backend.packed8_cache.resident_packed8(maximum_bytes=128 * 1024**2) as cache:
        filled = run_scan("partial-fill")
        assert filled.exit_code == 0, filled.stderr_chunks
        with monkeypatch.context() as rejected:
            rejected.setattr(jax.dlpack, "from_dlpack", reject_import)
            failed = run_scan("partial-failure")
        assert failed.exit_code != 0
        assert "injected unconsumed slab" in "".join(failed.stderr_chunks)
        previous_hits = cache.prepared_hits
        previous_misses = cache.misses
        with monkeypatch.context() as retained_imports:
            retained_imports.setattr(jax.dlpack, "from_dlpack", retain_import)
            retry = run_scan("partial-retry")
        assert retry.exit_code == 0, retry.stderr_chunks
        assert len(retained) == 4
        chunk_size = metadata_integer(workflow.g_cli_options, "chunk_size")
        block_count = (workflow.expected_row_count + chunk_size - 1) // chunk_size
        assert cache.prepared_hits - previous_hits == 1
        assert cache.misses - previous_misses == block_count - 1
        assert block_count > len(retained) + 1
        observed = tests.parity.harness.read_direct_parquet_dataset(tmp_path / "partial-retry")
        assert observed.equals(binary_approximate_firth_parity_results.observed_results)
        retained.clear()
