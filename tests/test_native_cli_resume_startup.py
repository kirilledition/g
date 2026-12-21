"""Verify native resume validation precedes optional JAX runtime initialization."""

from __future__ import annotations

import enum
import hashlib
import importlib.abc
import importlib.machinery
import json
import math
import os
import subprocess
import sys
import types
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import tests.test_native_cli_interruptions as interruption_tests


class StartupStage(enum.StrEnum):
    NONE = "none"
    IMPORT = "import"
    CONFIGURATION = "configuration"
    DEVICES = "devices"
    BACKEND = "backend"


class ResumeDamage(enum.StrEnum):
    MISSING_PART = "missing-part"
    CORRUPT_PART = "corrupt-part"


class ResumeChange(enum.StrEnum):
    PHENOTYPE = "phenotype"
    PREDICTION = "prediction"
    NUMERICAL_POLICY = "numerical-policy"
    HARDWARE_POLICY = "hardware-policy"
    PROVENANCE = "provenance"


@dataclass(frozen=True)
class StartupScenario:
    directory: Path
    stage: StartupStage = StartupStage.NONE
    failure: interruption_tests.FailureKind = interruption_tests.FailureKind.NONE
    interrupt_second_chromosome: bool = False
    resume_with_conflicting_cache: bool = False
    mode: interruption_tests.BackendMode = interruption_tests.BackendMode.QUANTITATIVE
    p_threshold: float = interruption_tests.P_THRESHOLD


@dataclass(frozen=True)
class StartupObservation:
    exit_code: int
    stdout: str
    stderr: str
    startup_calls: list[str]
    visited_stages: list[str]
    jax_imported: bool


@dataclass(frozen=True)
class ArtifactSignatures:
    manifest: str
    parts: dict[str, str]


class StartupProbe:
    def __init__(self, scenario: StartupScenario) -> None:
        self.scenario = scenario
        self.calls: list[StartupStage] = []

    def checkpoint(self, stage: StartupStage) -> None:
        self.calls.append(stage)
        if stage != self.scenario.stage:
            return
        if self.scenario.failure == interruption_tests.FailureKind.KEYBOARD_INTERRUPT:
            raise KeyboardInterrupt
        if self.scenario.failure == interruption_tests.FailureKind.MEMORY_ERROR:
            raise MemoryError
        if self.scenario.failure == interruption_tests.FailureKind.RUNTIME_ERROR:
            raise RuntimeError(f"Startup sentinel rejected {stage}; KeyboardInterrupt is only text")


class RejectJaxImports(importlib.abc.MetaPathFinder):
    def __init__(self, probe: StartupProbe) -> None:
        self.probe = probe

    def find_spec(
        self,
        fullname: str,
        path: typing.Sequence[str] | None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname in {"jax", "jaxlib", "g.jax_backend"}:
            self.probe.checkpoint(StartupStage.IMPORT)
        return None


class ObservedJaxConfig:
    def __init__(self, probe: StartupProbe) -> None:
        self.probe = probe

    def update(self, setting_name: str, value: object) -> None:
        self.probe.checkpoint(StartupStage.CONFIGURATION)


class ObservedJaxModule(types.ModuleType):
    __version__ = interruption_tests.StubJaxModule.__version__
    default_backend = staticmethod(interruption_tests.StubJaxModule.default_backend)

    def __init__(self, probe: StartupProbe) -> None:
        super().__init__("jax")
        self.probe = probe
        self.config = ObservedJaxConfig(probe)

    def devices(self) -> list[object]:
        self.probe.checkpoint(StartupStage.DEVICES)
        raise AssertionError("The CPU-only fixture must never discover JAX devices")


class ObservedBackendModule(interruption_tests.StubBackendModule):
    def __init__(self, backend: interruption_tests.StubBackend, probe: StartupProbe) -> None:
        super().__init__(backend)
        self.probe = probe

    def create_backend(
        self, *, minimum_variance: float, relative_variance_tolerance: float, **options: object
    ) -> interruption_tests.StubBackend:
        self.probe.checkpoint(StartupStage.BACKEND)
        return super().create_backend(
            minimum_variance=minimum_variance,
            relative_variance_tolerance=relative_variance_tolerance,
            **options,
        )


def native_arguments(directory: Path) -> list[str]:
    """Keep the shared QT status fixture on the same native arguments."""
    return interruption_tests.native_arguments(directory)


def run_child_scenario(scenario: StartupScenario) -> None:
    import g._core

    callback_failure = (
        interruption_tests.FailureKind.KEYBOARD_INTERRUPT
        if scenario.interrupt_second_chromosome
        else interruption_tests.FailureKind.NONE
    )
    backend = interruption_tests.StubBackend(
        interruption_tests.CallbackScenario(
            scenario.directory,
            interruption_tests.CallbackStage.PREPARE_CHROMOSOME,
            callback_failure,
            2,
            scenario.mode,
        ),
    )
    probe = StartupProbe(scenario)
    assert "jax" not in sys.modules
    if scenario.stage == StartupStage.IMPORT:
        sys.meta_path.insert(0, RejectJaxImports(probe))
    else:
        sys.modules["jax"] = ObservedJaxModule(probe)
        sys.modules["jaxlib"] = interruption_tests.StubJaxlibModule("jaxlib")
        sys.modules["g.jax_backend"] = ObservedBackendModule(backend, probe)
    arguments = interruption_tests.native_arguments(scenario.directory, scenario.mode, p_threshold=scenario.p_threshold)
    result = g._core.cli.run(arguments)
    if scenario.resume_with_conflicting_cache:
        assert result.exit_code == 0, "".join(result.stderr_chunks)
        assert StartupStage.CONFIGURATION in probe.calls
        assert StartupStage.BACKEND in probe.calls
        baseline_signatures = artifact_signatures(scenario.directory)
        enable_resume(scenario.directory)
        config_path = scenario.directory / "run.toml"
        cache_directory = json.dumps(str(scenario.directory / "different-jax-cache"))
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                "cpu_threads = 1", f"cpu_threads = 1\njax_cache_dir = {cache_directory}"
            ),
            encoding="utf-8",
        )
        probe.calls.clear()
        backend.visited_stages.clear()
        result = g._core.cli.run(arguments)
        assert artifact_signatures(scenario.directory) == baseline_signatures
    print(
        json.dumps(
            {
                "exit_code": result.exit_code,
                "stdout": "".join(result.stdout_chunks),
                "stderr": "".join(result.stderr_chunks),
                "startup_calls": probe.calls,
                "visited_stages": backend.visited_stages,
                "jax_imported": "jax" in sys.modules,
            },
        ),
    )


def observe_startup(scenario: StartupScenario) -> StartupObservation:
    environment = os.environ.copy()
    repository_directory = Path(__file__).resolve().parents[1]
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (environment.get("PYTHONPATH", ""), str(repository_directory)) if value
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            str(scenario.directory),
            scenario.stage.value,
            scenario.failure.value,
            str(int(scenario.interrupt_second_chromosome)),
            str(int(scenario.resume_with_conflicting_cache)),
            scenario.mode.value,
            str(scenario.p_threshold),
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    observation = typing.cast("dict[str, object]", json.loads(completed.stdout))
    return StartupObservation(
        exit_code=typing.cast("int", observation["exit_code"]),
        stdout=typing.cast("str", observation["stdout"]),
        stderr=typing.cast("str", observation["stderr"]),
        startup_calls=typing.cast("list[str]", observation["startup_calls"]),
        visited_stages=typing.cast("list[str]", observation["visited_stages"]),
        jax_imported=typing.cast("bool", observation["jax_imported"]),
    )


def enable_resume(directory: Path) -> None:
    config_path = directory / "run.toml"
    config_path.write_text(config_path.read_text(encoding="utf-8") + "resume = true\n", encoding="utf-8")


def artifact_signatures(
    directory: Path, mode: interruption_tests.BackendMode = interruption_tests.BackendMode.QUANTITATIVE
) -> ArtifactSignatures:
    manifest_json = json.dumps(interruption_tests.read_manifest(directory, mode), sort_keys=True).encode("utf-8")
    parts_directory = interruption_tests.native_run_directory(directory, mode) / "parts"
    return ArtifactSignatures(
        manifest=hashlib.sha256(manifest_json).hexdigest(),
        parts={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in parts_directory.glob("*.parquet")},
    )


def complete_fixture(
    directory: Path, mode: interruption_tests.BackendMode = interruption_tests.BackendMode.QUANTITATIVE
) -> ArtifactSignatures:
    interruption_tests.write_native_inputs(directory, mode)
    observed = observe_startup(StartupScenario(directory, mode=mode))
    assert observed.exit_code == 0, observed
    assert StartupStage.CONFIGURATION in observed.startup_calls
    assert StartupStage.BACKEND in observed.startup_calls
    assert interruption_tests.read_manifest(directory, mode)["status"] == "completed"
    return artifact_signatures(directory, mode)


def read_execution_summary(directory: Path) -> dict[str, object]:
    """Return the latest invocation's completion counters from the native telemetry stream."""
    events_path = directory / "output.g" / "logs" / "events.jsonl"
    lines = events_path.read_text(encoding="utf-8").splitlines()
    records = [typing.cast("dict[str, object]", json.loads(line)) for line in lines]
    return next(record for record in reversed(records) if record.get("event") == "association_execution_summary")


def test_execution_summary_counts_only_current_invocation(tmp_path: Path) -> None:
    """Distinguish an executed CPU scan from a resume that bypasses JAX entirely."""
    config = interruption_tests.write_native_inputs(tmp_path)
    initial_config = config.read_text(encoding="utf-8")
    config.write_text(initial_config.replace("telemetry = 'off'", "telemetry = 'progress'"), encoding="utf-8")
    first = observe_startup(StartupScenario(tmp_path))
    assert first.exit_code == 0, first
    summary = read_execution_summary(tmp_path)
    assert summary["requested_device"] == "cpu"
    assert summary["jax_platform"] == "cpu"
    assert summary["decoder"] == "host"
    assert summary["genotype_format"] == "dosage"
    assert summary["processed_chunk_count"] == summary["host_decode_count"] == 2
    assert summary["shared_source_decode_count"] == summary["nvcomp_decode_count"] == 0
    assert summary["firth_candidate_count"] == 0
    assert summary["firth_components"] == "not_applicable"
    assert summary["firth_fallback_reason"] is None
    assert summary["decoder_fallback_reason"] is None

    enable_resume(tmp_path)
    scenario = StartupScenario(tmp_path, StartupStage.IMPORT, interruption_tests.FailureKind.RUNTIME_ERROR)
    resumed = observe_startup(scenario)
    assert resumed.exit_code == 0, resumed
    assert not resumed.jax_imported
    summary = read_execution_summary(tmp_path)
    assert summary["jax_platform"] == summary["decoder"] == "none"
    assert summary["processed_chunk_count"] == summary["host_decode_count"] == 0


@pytest.mark.parametrize("stage", [StartupStage.IMPORT, StartupStage.CONFIGURATION, StartupStage.BACKEND])
def test_completed_resume_skips_jax_startup(tmp_path: Path, stage: StartupStage) -> None:
    baseline = complete_fixture(tmp_path)
    enable_resume(tmp_path)

    observed = observe_startup(StartupScenario(tmp_path, stage, interruption_tests.FailureKind.RUNTIME_ERROR))

    assert observed.exit_code == 0, observed
    assert "Success. Run saved to" in observed.stdout
    assert observed.startup_calls == []
    assert observed.visited_stages == []
    if stage == StartupStage.IMPORT:
        assert not observed.jax_imported
    assert artifact_signatures(tmp_path) == baseline


@pytest.mark.parametrize("mode", list(interruption_tests.BackendMode))
def test_resume_preserves_statistic_contract_and_threshold(
    tmp_path: Path, mode: interruption_tests.BackendMode
) -> None:
    """Keep the legacy QT plan stable and record binary64 policy only for the relevant BT modes."""
    baseline = complete_fixture(tmp_path, mode)
    manifest = interruption_tests.read_manifest(tmp_path, mode)
    plan = typing.cast("dict[str, object]", manifest["execution_plan"])
    writer = typing.cast("dict[str, object]", plan["output_writer"])
    assert "result_statistic_dtype" not in writer
    assert writer["result_statistic_dtypes"] == {
        "BETA": "float32",
        "SE": "float32",
        "CHISQ": "float64",
        "LOG10P": "float64",
    }

    selection = typing.cast("dict[str, object]", plan["binary_correction_plan"])
    policy = typing.cast("dict[str, object]", plan["jax_policy"])
    assert plan["association_backend"] == {"kind": "jax_dosage", "genotype_format": "dosage"}
    assert "binary_firth_packed8_policy" not in policy
    if mode == interruption_tests.BackendMode.QUANTITATIVE:
        # The unused default threshold contributes to the existing QT plan hash.
        assert selection["p_threshold"] == float(np.float32(interruption_tests.P_THRESHOLD))
        assert "binary_covariate_policy" not in policy
        assert "binary_score_validity_policy" not in policy
        assert "binary_dosage_precision_policy" not in policy
        assert policy["linear_dosage_precision_policy"] == "oriented_float64_above_8_bits_v1"
    else:
        assert selection["p_threshold"] == interruption_tests.P_THRESHOLD
        assert policy["binary_covariate_policy"] == "centered_scaled_qr_exact_binary_scales_v4"
        assert policy["binary_score_validity_policy"] == "weighted_qr_float64_integer_accumulation_v4"
        assert policy["binary_dosage_precision_policy"] == "oriented_before_rounding_all_widths_v2"
    if mode == interruption_tests.BackendMode.BINARY_FIRTH:
        assert policy["binary_firth_selection_policy"] == "strict_float64_log10p_v1"
        assert policy["binary_firth_projection_policy"] == "weighted_residual_float64_v1"
    else:
        assert "binary_firth_selection_policy" not in policy
        assert "binary_firth_projection_policy" not in policy

    enable_resume(tmp_path)
    observed = observe_startup(
        StartupScenario(tmp_path, StartupStage.IMPORT, interruption_tests.FailureKind.RUNTIME_ERROR, mode=mode)
    )
    assert observed.exit_code == 0, observed
    assert not observed.jax_imported
    assert not observed.startup_calls
    assert not observed.visited_stages
    assert artifact_signatures(tmp_path, mode) == baseline


@pytest.mark.parametrize(
    "mode", [interruption_tests.BackendMode.BINARY_SCORE, interruption_tests.BackendMode.BINARY_FIRTH]
)
@pytest.mark.parametrize(
    ("field", "previous"),
    [
        ("binary_covariate_policy", "centered_scaled_float64_qr_to_float32_v2"),
        ("binary_covariate_policy", "centered_scaled_qr_float64_single_predictor_v3"),
        ("binary_score_validity_policy", "weighted_qr_float64_score_v3"),
    ],
)
def test_resume_rejects_each_previous_binary_policy_before_jax(
    tmp_path: Path, mode: interruption_tests.BackendMode, field: str, previous: str
) -> None:
    """Reject outdated binary policies before importing JAX or touching output files."""
    assert_binary_policy_rejected_before_jax(tmp_path, mode, field, previous)


@pytest.mark.parametrize("previous", [None, "unknown"])
def test_resume_rejects_incompatible_firth_projection_before_jax(tmp_path: Path, previous: str | None) -> None:
    """Reject Firth results that predate double-precision residualization."""
    assert_binary_policy_rejected_before_jax(
        tmp_path, interruption_tests.BackendMode.BINARY_FIRTH, "binary_firth_projection_policy", previous
    )


@pytest.mark.parametrize("previous", [None, "unknown"])
def test_resume_rejects_incompatible_packed8_firth_before_jax(tmp_path: Path, previous: str | None) -> None:
    """Exercise native packed8 resume validation on a CPU host before discovering GPU devices."""
    mode = interruption_tests.BackendMode.BINARY_FIRTH
    complete_fixture(tmp_path, mode)
    enable_resume(tmp_path)
    config = tmp_path / "run.toml"
    config.write_text(
        config.read_text(encoding="utf-8").replace("[compute]", "[compute]\ndevice = 'gpu'"), encoding="utf-8"
    )
    # Model a saved packed8 plan on the same compatible 8-bit BGEN. A mismatch
    # must be diagnosed before looking at the dosage fixture's Parquet parts.
    manifest = interruption_tests.read_manifest(tmp_path, mode)
    plan = typing.cast("dict[str, object]", manifest["execution_plan"])
    plan["association_backend"] = {"kind": "jax_packed8", "genotype_format": "packed8"}
    policy = typing.cast("dict[str, object]", plan["jax_policy"])
    policy["device"] = "gpu"
    del policy["binary_dosage_precision_policy"]
    if previous is not None:
        policy["binary_firth_packed8_policy"] = previous
    assert_saved_policy_rejected_before_jax(tmp_path, mode, manifest, "binary_firth_packed8_policy")


def assert_binary_policy_rejected_before_jax(
    tmp_path: Path, mode: interruption_tests.BackendMode, field: str, previous: str | None
) -> None:
    """Verify a missing or changed policy blocks resume before startup and any output mutation."""
    complete_fixture(tmp_path, mode)
    enable_resume(tmp_path)
    manifest = interruption_tests.read_manifest(tmp_path, mode)
    plan = typing.cast("dict[str, object]", manifest["execution_plan"])
    policy = typing.cast("dict[str, object]", plan["jax_policy"])
    assert policy[field] != previous
    if previous is None:
        del policy[field]
    else:
        policy[field] = previous
    assert_saved_policy_rejected_before_jax(tmp_path, mode, manifest, field)


def assert_saved_policy_rejected_before_jax(
    tmp_path: Path, mode: interruption_tests.BackendMode, manifest: dict[str, object], field: str
) -> None:
    """Check the precise plan mismatch and preserve the entire run directory."""
    directory = interruption_tests.native_run_directory(tmp_path, mode)
    (directory / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def output_contents() -> dict[Path, bytes]:
        """Capture the manifest, config, Parquet parts and their recovery receipts."""
        return {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}

    before = output_contents()

    observed = observe_startup(
        StartupScenario(tmp_path, StartupStage.IMPORT, interruption_tests.FailureKind.RUNTIME_ERROR, mode=mode)
    )

    assert observed.exit_code == 1, observed
    assert f"Run manifest field 'execution_plan.jax_policy.{field}' is incompatible" in observed.stderr
    assert not observed.jax_imported
    assert not observed.startup_calls
    assert not observed.visited_stages
    assert output_contents() == before


@pytest.mark.parametrize(
    "mode", [interruption_tests.BackendMode.BINARY_SCORE, interruption_tests.BackendMode.BINARY_FIRTH]
)
def test_resume_rejects_legacy_binary_plan_before_jax(tmp_path: Path, mode: interruption_tests.BackendMode) -> None:
    """Reject the previous single-precision writer and binary score policy without touching results."""
    complete_fixture(tmp_path, mode)
    enable_resume(tmp_path)
    directory = interruption_tests.native_run_directory(tmp_path, mode)
    manifest = interruption_tests.read_manifest(tmp_path, mode)
    plan = typing.cast("dict[str, object]", manifest["execution_plan"])
    writer = typing.cast("dict[str, object]", plan["output_writer"])
    del writer["result_statistic_dtypes"]
    writer["result_statistic_dtype"] = "float32"
    policy = typing.cast("dict[str, object]", plan["jax_policy"])
    policy["binary_score_validity_policy"] = "reject_uniform_dosages_tiled_float64_score_v2"
    policy["binary_dosage_precision_policy"] = "oriented_float64_above_8_bits_v1"
    policy.pop("binary_firth_selection_policy", None)
    policy.pop("binary_firth_projection_policy", None)
    selection = typing.cast("dict[str, object]", plan["binary_correction_plan"])
    selection["p_threshold"] = float(np.float32(interruption_tests.P_THRESHOLD))
    (directory / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    before = artifact_signatures(tmp_path, mode)

    observed = observe_startup(
        StartupScenario(tmp_path, StartupStage.IMPORT, interruption_tests.FailureKind.RUNTIME_ERROR, mode=mode)
    )

    assert observed.exit_code == 1, observed
    assert "incompatible with the requested run" in observed.stderr
    assert not observed.jax_imported
    assert not observed.startup_calls
    assert not observed.visited_stages
    assert artifact_signatures(tmp_path, mode) == before


def test_resume_rejects_adjacent_firth_threshold_before_jax(tmp_path: Path) -> None:
    """A one-ulp binary64 change must invalidate the plan even when float32 values match."""
    mode = interruption_tests.BackendMode.BINARY_FIRTH
    baseline = complete_fixture(tmp_path, mode)
    enable_resume(tmp_path)
    threshold = math.nextafter(interruption_tests.P_THRESHOLD, math.inf)
    assert np.float32(threshold) == np.float32(interruption_tests.P_THRESHOLD)

    observed = observe_startup(
        StartupScenario(
            tmp_path,
            StartupStage.IMPORT,
            interruption_tests.FailureKind.RUNTIME_ERROR,
            mode=mode,
            p_threshold=threshold,
        )
    )

    assert observed.exit_code == 1, observed
    assert "incompatible with the requested run" in observed.stderr
    assert "p_threshold" in observed.stderr
    assert not observed.jax_imported
    assert not observed.startup_calls
    assert not observed.visited_stages
    assert artifact_signatures(tmp_path, mode) == baseline


@pytest.mark.parametrize("mode", list(interruption_tests.BackendMode))
@pytest.mark.parametrize("column", ["BETA", "SE", "CHISQ", "LOG10P"])
def test_resume_rejects_wrong_statistic_dtype_with_matching_hashes(
    tmp_path: Path, mode: interruption_tests.BackendMode, column: str
) -> None:
    """Check each statistic's physical precision even when all part digests agree."""
    complete_fixture(tmp_path, mode)
    enable_resume(tmp_path)
    directory = interruption_tests.native_run_directory(tmp_path, mode)
    manifest = interruption_tests.read_manifest(tmp_path, mode)
    part = next((directory / "parts").glob("*.parquet"))
    table = pq.read_table(part)
    # Keep both footer bindings when changing the type of only one column.
    metadata = pq.read_metadata(part).metadata
    assert metadata is not None
    table = table.replace_schema_metadata(
        {key: metadata[key] for key in (b"g.output.chunk_commits", b"g.output.execution_plan_hash")}
    )
    position = table.schema.get_field_index(column)
    wrong_type = pa.float64() if column in ("BETA", "SE") else pa.float32()
    assert table.schema.field(position).type != wrong_type
    changed = table.set_column(
        position, pa.field(column, wrong_type, nullable=False), table.column(column).cast(wrong_type)
    )
    pq.write_table(changed, part)
    digest = hashlib.sha256(part.read_bytes()).hexdigest()
    typing.cast("dict[str, str]", manifest["part_sha256"])[part.name] = digest
    (directory / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    part.with_name(f".{part.name}.sha256").write_text(digest, encoding="ascii")
    before = artifact_signatures(tmp_path, mode)

    observed = observe_startup(
        StartupScenario(tmp_path, StartupStage.IMPORT, interruption_tests.FailureKind.RUNTIME_ERROR, mode=mode)
    )

    assert observed.exit_code == 1, observed
    assert "incompatible schema" in observed.stderr
    assert not observed.jax_imported
    assert not observed.startup_calls
    assert not observed.visited_stages
    assert artifact_signatures(tmp_path, mode) == before


def test_completed_resume_rejects_configured_process_cache_conflict(tmp_path: Path) -> None:
    interruption_tests.write_native_inputs(tmp_path)

    observed = observe_startup(StartupScenario(tmp_path, resume_with_conflicting_cache=True))

    assert observed.exit_code == 1, observed
    assert "JAX runtime is already configured" in observed.stderr
    assert "incompatible settings" in observed.stderr
    assert "jax-cache-directory" in observed.stderr
    assert observed.startup_calls == []
    assert observed.visited_stages == []
    assert "Success." not in observed.stdout
    assert interruption_tests.read_manifest(tmp_path)["status"] == "completed"


@pytest.mark.parametrize("damage", list(ResumeDamage))
def test_completed_resume_validates_committed_parts_before_jax(tmp_path: Path, damage: ResumeDamage) -> None:
    complete_fixture(tmp_path)
    enable_resume(tmp_path)
    part_path = next((interruption_tests.native_run_directory(tmp_path) / "parts").glob("*.parquet"))
    if damage == ResumeDamage.MISSING_PART:
        part_path.unlink()
    else:
        part_path.write_bytes(b"corrupt parquet part")
    damaged_signatures = artifact_signatures(tmp_path)

    observed = observe_startup(
        StartupScenario(tmp_path, StartupStage.IMPORT, interruption_tests.FailureKind.RUNTIME_ERROR),
    )

    assert observed.exit_code == 1, observed
    assert observed.startup_calls == []
    assert observed.visited_stages == []
    assert "Success." not in observed.stdout
    if damage == ResumeDamage.MISSING_PART:
        assert "missing chunk file" in observed.stderr
    else:
        assert "parquet" in observed.stderr.lower()
    assert artifact_signatures(tmp_path) == damaged_signatures


@pytest.mark.parametrize("change", list(ResumeChange))
def test_completed_resume_validates_inputs_and_provenance_before_jax(tmp_path: Path, change: ResumeChange) -> None:
    complete_fixture(tmp_path)
    enable_resume(tmp_path)
    if change == ResumeChange.PHENOTYPE:
        input_path = tmp_path / "phenotypes.tsv"
        input_path.write_text(input_path.read_text(encoding="utf-8").replace("i4\t6", "i4\t7"), encoding="utf-8")
    elif change == ResumeChange.PREDICTION:
        input_path = tmp_path / "predictions.loco"
        input_path.write_text(
            input_path.read_text(encoding="utf-8").replace("23 0 0 0 0", "23 0 0 0 1"), encoding="utf-8"
        )
    elif change == ResumeChange.HARDWARE_POLICY:
        config_path = tmp_path / "run.toml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace("cpu_threads = 1", "cpu_threads = 1\ndevice = 'gpu'"),
            encoding="utf-8",
        )
    elif change == ResumeChange.NUMERICAL_POLICY:
        config_path = tmp_path / "run.toml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                "cpu_threads = 1", "cpu_threads = 1\nlinear_minimum_variance = 0.01"
            ),
            encoding="utf-8",
        )
    else:
        manifest = interruption_tests.read_manifest(tmp_path)
        execution_plan = typing.cast("dict[str, object]", manifest["execution_plan"])
        execution_plan["sample_set_fingerprint"] = "changed provenance"
        manifest_path = interruption_tests.native_run_directory(tmp_path) / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    changed_signatures = artifact_signatures(tmp_path)

    observed = observe_startup(
        StartupScenario(tmp_path, StartupStage.IMPORT, interruption_tests.FailureKind.RUNTIME_ERROR),
    )

    assert observed.exit_code == 1, observed
    assert "incompatible with the requested run" in observed.stderr
    assert observed.startup_calls == []
    assert observed.visited_stages == []
    assert artifact_signatures(tmp_path) == changed_signatures


@pytest.mark.parametrize("mode", list(interruption_tests.BackendMode))
def test_partial_resume_initializes_backend_and_computes_only_pending_chromosome(
    tmp_path: Path, mode: interruption_tests.BackendMode
) -> None:
    interruption_tests.write_native_inputs(tmp_path, mode)
    interrupted = observe_startup(StartupScenario(tmp_path, interrupt_second_chromosome=True, mode=mode))
    assert interrupted.exit_code == 130, interrupted
    manifest = interruption_tests.read_manifest(tmp_path, mode)
    assert manifest["status"] == "interrupted"
    assert len(typing.cast("list[object]", manifest["committed_chunks"])) == 1
    preserved_parts = artifact_signatures(tmp_path, mode).parts
    enable_resume(tmp_path)

    resumed = observe_startup(StartupScenario(tmp_path, mode=mode))

    assert resumed.exit_code == 0, resumed
    assert StartupStage.CONFIGURATION in resumed.startup_calls
    assert resumed.startup_calls.count(StartupStage.BACKEND) == 1
    assert resumed.visited_stages.count(interruption_tests.CallbackStage.PREPARE_CHROMOSOME) == 1
    assert resumed.visited_stages.count(interruption_tests.CallbackStage.COMPUTE_BATCH) == 1
    completed_manifest = interruption_tests.read_manifest(tmp_path, mode)
    assert completed_manifest["status"] == "completed"
    assert "interrupted_signal" not in completed_manifest
    assert len(typing.cast("list[object]", completed_manifest["committed_chunks"])) == 2
    completed_parts = artifact_signatures(tmp_path, mode).parts
    assert preserved_parts.items() <= completed_parts.items()
    part_paths = sorted((interruption_tests.native_run_directory(tmp_path, mode) / "parts").glob("*.parquet"))
    tables = [pq.read_table(path) for path in part_paths]
    assert [chromosome for table in tables for chromosome in table.column("CHROM").to_pylist()] == ["22", "23"]
    for table in tables:
        assert table.schema.field("CHISQ").type == table.schema.field("LOG10P").type == pa.float64()
        assert table.column("CHISQ").to_pylist() == [interruption_tests.CHI_SQUARED]
        assert table.column("LOG10P").to_pylist() == [interruption_tests.LOG10_P_VALUE]


def test_empty_startup_memory_error_keeps_type_and_gives_one_hint(tmp_path: Path) -> None:
    """An allocation failure can precede backend delivery and carry no exception text."""
    interruption_tests.write_native_inputs(tmp_path)
    observed = observe_startup(
        StartupScenario(tmp_path, StartupStage.BACKEND, interruption_tests.FailureKind.MEMORY_ERROR)
    )

    assert observed.exit_code == 1, observed
    assert "MemoryError" in observed.stderr
    assert observed.stderr.count("--bsize") == 1
    assert observed.visited_stages == []
    assert not (tmp_path / "output.g").exists()


@pytest.mark.parametrize("stage", [StartupStage.CONFIGURATION, StartupStage.BACKEND])
@pytest.mark.parametrize(
    "failure",
    [interruption_tests.FailureKind.KEYBOARD_INTERRUPT, interruption_tests.FailureKind.RUNTIME_ERROR],
)
def test_fresh_startup_failures_preserve_error_kind_without_creating_output(
    tmp_path: Path, stage: StartupStage, failure: interruption_tests.FailureKind
) -> None:
    interruption_tests.write_native_inputs(tmp_path)

    observed = observe_startup(StartupScenario(tmp_path, stage, failure))

    assert stage in observed.startup_calls
    assert observed.visited_stages == []
    assert not (tmp_path / "output.g").exists()
    assert "Success." not in observed.stdout
    if failure == interruption_tests.FailureKind.KEYBOARD_INTERRUPT:
        assert observed.exit_code == 130, observed
        assert "Interrupted by SIGINT" in observed.stderr
        assert "saved committed output for resume" not in observed.stderr
    else:
        assert observed.exit_code == 1, observed
        assert "Startup sentinel rejected" in observed.stderr
        assert "Interrupted by SIGINT" not in observed.stderr


@pytest.mark.parametrize("stage", [StartupStage.CONFIGURATION, StartupStage.BACKEND])
@pytest.mark.parametrize(
    "failure",
    [interruption_tests.FailureKind.KEYBOARD_INTERRUPT, interruption_tests.FailureKind.RUNTIME_ERROR],
)
def test_resume_startup_failures_preserve_commits_and_typed_interruption(
    tmp_path: Path, stage: StartupStage, failure: interruption_tests.FailureKind
) -> None:
    interruption_tests.write_native_inputs(tmp_path)
    interrupted = observe_startup(StartupScenario(tmp_path, interrupt_second_chromosome=True))
    assert interrupted.exit_code == 130, interrupted
    baseline_manifest = interruption_tests.read_manifest(tmp_path)
    baseline_commits = typing.cast("list[object]", baseline_manifest["committed_chunks"])
    assert len(baseline_commits) == 1
    baseline_parts = artifact_signatures(tmp_path).parts
    enable_resume(tmp_path)

    observed = observe_startup(StartupScenario(tmp_path, stage, failure))

    assert stage in observed.startup_calls
    assert observed.visited_stages == []
    assert "Success." not in observed.stdout
    manifest = interruption_tests.read_manifest(tmp_path)
    assert manifest["committed_chunks"] == baseline_commits
    assert artifact_signatures(tmp_path).parts == baseline_parts
    if failure == interruption_tests.FailureKind.KEYBOARD_INTERRUPT:
        assert observed.exit_code == 130, observed
        assert "Interrupted by SIGINT" in observed.stderr
        assert "saved committed output for resume" in observed.stderr
        assert manifest["status"] == "interrupted"
        assert manifest["interrupted_signal"] == "SIGINT"
    else:
        assert observed.exit_code == 1, observed
        assert "Startup sentinel rejected" in observed.stderr
        assert "Interrupted by SIGINT" not in observed.stderr
        assert manifest["status"] != "completed"
        assert "interrupted_signal" not in manifest


if __name__ == "__main__":
    run_child_scenario(
        StartupScenario(
            Path(sys.argv[1]),
            StartupStage(sys.argv[2]),
            interruption_tests.FailureKind(sys.argv[3]),
            interrupt_second_chromosome=bool(int(sys.argv[4])),
            resume_with_conflicting_cache=bool(int(sys.argv[5])),
            mode=interruption_tests.BackendMode(sys.argv[6]),
            p_threshold=float(sys.argv[7]),
        ),
    )
