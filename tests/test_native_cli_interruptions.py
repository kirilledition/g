"""Exercise native interruption handling without initializing JAX or compiling kernels."""

from __future__ import annotations

import enum
import json
import signal
import struct
import subprocess
import sys
import types
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


class BackendMode(enum.StrEnum):
    """Association backends exposed by the native frontend."""

    QUANTITATIVE = "qt"
    BINARY_SCORE = "score"
    BINARY_FIRTH = "firth"


class CallbackStage(enum.StrEnum):
    """Native-to-Python callbacks covered by the interruption contract."""

    PREPARE_GROUP = "prepare_group"
    PREPARE_CHROMOSOME = "prepare_chromosome"
    TRANSFER_BATCH = "transfer_batch"
    COMPUTE_BATCH = "compute_batch"
    MATERIALIZE_BATCH = "materialize_batch"


class FailureKind(enum.StrEnum):
    """Distinguish typed interruptions, real signals, and ordinary failures."""

    NONE = "none"
    KEYBOARD_INTERRUPT = "keyboard-interrupt"
    SIGINT = "sigint"
    RUNTIME_ERROR = "runtime-error"
    MEMORY_ERROR = "memory-error"
    XLA_OUT_OF_MEMORY = "xla-out-of-memory"
    XLA_ALLOCATION = "xla-allocation"
    XLA_THREADS = "xla-threads"
    QUOTED_FAILURE = "quoted-failure"
    FLAT_BETA = "flat-beta"
    WIDE_BETA = "wide-beta"
    WIDE_STANDARD_ERROR = "wide-standard-error"
    NARROW_CHI_SQUARED = "narrow-chi-squared"
    NARROW_LOG10_P_VALUE = "narrow-log10-p-value"
    SHORT_LOG10_P_VALUE = "short-log10-p-value"


SIMULATED_ERRORS = {
    FailureKind.MEMORY_ERROR: "host allocation sentinel",
    FailureKind.XLA_OUT_OF_MEMORY: "RESOURCE_EXHAUSTED: Out of memory while trying to allocate 4096 bytes.",
    FailureKind.XLA_ALLOCATION: "RESOURCE_EXHAUSTED: Failed to allocate 8192 bytes on device 0.",
    FailureKind.XLA_THREADS: "RESOURCE_EXHAUSTED: Failed to allocate 8 worker threads.",
    FailureKind.QUOTED_FAILURE: "MemoryError is only text. Example: RESOURCE_EXHAUSTED: Out of memory.",
}


@dataclass(frozen=True)
class CallbackScenario:
    directory: Path
    stage: CallbackStage
    failure: FailureKind
    occurrence: int
    mode: BackendMode = BackendMode.QUANTITATIVE
    variants_per_chromosome: int = 1


# These two test values would round away from the original numbers in float32.
CHI_SQUARED = 3.841458820694124
LOG10_P_VALUE = 1.3010299904783393
P_THRESHOLD = 0.05
type StubStatistic = npt.NDArray[np.float32] | npt.NDArray[np.float64]


@dataclass(frozen=True)
class StubAssociation:
    beta: StubStatistic
    standard_error: StubStatistic
    chi_squared: StubStatistic
    log10_p_value: StubStatistic
    correction_code: npt.NDArray[np.uint8] | None


@dataclass(frozen=True)
class StubMaterializedBatch:
    association: StubAssociation
    raw_packed8_statistics: None
    firth_candidate_count: int | None


class StubBackend:
    """Produce fixed host statistics while preserving the native callback lifecycle."""

    def __init__(self, scenario: CallbackScenario) -> None:
        self.scenario = scenario
        self.visited_stages: list[CallbackStage] = []

    def checkpoint(self, stage: CallbackStage) -> None:
        self.visited_stages.append(stage)
        if stage != self.scenario.stage or self.visited_stages.count(stage) != self.scenario.occurrence:
            return
        if self.scenario.failure == FailureKind.KEYBOARD_INTERRUPT:
            raise KeyboardInterrupt
        if self.scenario.failure == FailureKind.SIGINT:
            signal.raise_signal(signal.SIGINT)
        elif self.scenario.failure == FailureKind.RUNTIME_ERROR:
            raise RuntimeError("KeyboardInterrupt is only text in this ordinary backend failure")
        elif self.scenario.failure == FailureKind.MEMORY_ERROR:
            raise MemoryError(SIMULATED_ERRORS[self.scenario.failure])
        elif self.scenario.failure in SIMULATED_ERRORS:
            raise RuntimeError(SIMULATED_ERRORS[self.scenario.failure])

    def prepare_group(
        self,
        phenotypes: npt.NDArray[np.float64],
        covariates: npt.NDArray[np.float64],
        source_sample_count: None,
        selected_sample_count: None,
        selection_start: None,
        selected_sample_indices: None,
    ) -> None:
        assert phenotypes.dtype == np.float64
        assert covariates.dtype == np.float64
        self.checkpoint(CallbackStage.PREPARE_GROUP)

    def prepare_chromosome(self, group: None, predictions: npt.NDArray[np.float64]) -> types.SimpleNamespace:
        assert predictions.dtype == np.float64
        self.checkpoint(CallbackStage.PREPARE_CHROMOSOME)
        converged = np.ones(1, dtype=np.bool_)
        return types.SimpleNamespace(
            null_logistic_converged=converged,
            score_state=types.SimpleNamespace(null_logistic_converged=converged),
            null_firth_converged=converged,
        )

    def transfer_batch(
        self,
        genotype_values: npt.NDArray[np.float32],
        genotype_mean: npt.NDArray[np.float32],
        imputed_dosage_square_sum: npt.NDArray[np.float32] | None,
        sparse_candidate_mask: npt.NDArray[np.bool_] | None,
    ) -> npt.NDArray[np.float32]:
        assert self.scenario.mode == BackendMode.QUANTITATIVE
        assert genotype_values.dtype == np.float32
        self.checkpoint(CallbackStage.TRANSFER_BATCH)
        return genotype_values

    def transfer_oriented_dosage(
        self,
        genotype_values: npt.NDArray[np.float64],
        genotype_mean: npt.NDArray[np.float32],
        imputed_dosage_square_sum: npt.NDArray[np.float32] | None,
        sparse_candidate_mask: npt.NDArray[np.bool_] | None,
    ) -> npt.NDArray[np.float64]:
        """Require the oriented binary route even for eight-bit unphased probabilities."""
        assert self.scenario.mode != BackendMode.QUANTITATIVE
        assert genotype_values.dtype == np.float64
        # Both allele orders yield the same oriented values. A rounded reciprocal changes the final dosage.
        np.testing.assert_array_equal(genotype_values[0], [2.0, 0.0, 1.0, 254.0 / 255.0])
        self.checkpoint(CallbackStage.TRANSFER_BATCH)
        return genotype_values

    def compute_batch(self, chromosome: types.SimpleNamespace, genotype_values: StubStatistic) -> StubStatistic:
        self.checkpoint(CallbackStage.COMPUTE_BATCH)
        return genotype_values

    def materialize_batch(
        self,
        result: StubStatistic,
        active_trait_indices: npt.NDArray[np.int32] | None,
        logical_variant_count: int,
    ) -> StubMaterializedBatch:
        self.checkpoint(CallbackStage.MATERIALIZE_BATCH)
        shape = (1, logical_variant_count)
        assert logical_variant_count == self.scenario.variants_per_chromosome
        offsets = np.arange(logical_variant_count, dtype=np.float64).reshape(shape)
        beta = np.repeat((offsets + 0.25).astype(np.float32), 2, axis=1)[:, ::2]
        standard_error = (offsets + 0.125).astype(np.float32)[:, ::-1]
        # Keep adjacent entries distinguishable only in float64 and exercise both stride directions.
        chi_squared = np.repeat(CHI_SQUARED + 1e-8 * offsets, 2, axis=1)[:, ::2]
        log10_p_value = (LOG10_P_VALUE + 1e-8 * offsets)[:, ::-1]
        use_firth = self.scenario.mode == BackendMode.BINARY_FIRTH
        correction_code = None
        if self.scenario.mode != BackendMode.QUANTITATIVE:
            correction_code = np.full(shape, 2 if use_firth else 0, dtype=np.uint8)
        failure = self.scenario.failure
        if failure == FailureKind.FLAT_BETA:
            beta = beta.reshape(-1)
        if failure == FailureKind.SHORT_LOG10_P_VALUE:
            log10_p_value = log10_p_value[:, :0]
        return StubMaterializedBatch(
            association=StubAssociation(
                beta=beta.astype(np.float64) if failure == FailureKind.WIDE_BETA else beta,
                standard_error=standard_error.astype(np.float64)
                if failure == FailureKind.WIDE_STANDARD_ERROR
                else standard_error,
                chi_squared=chi_squared.astype(np.float32)
                if failure == FailureKind.NARROW_CHI_SQUARED
                else chi_squared,
                log10_p_value=log10_p_value.astype(np.float32)
                if failure == FailureKind.NARROW_LOG10_P_VALUE
                else log10_p_value,
                correction_code=correction_code,
            ),
            raw_packed8_statistics=None,
            firth_candidate_count=logical_variant_count if use_firth else None,
        )


class StubJaxConfig:
    def update(self, setting_name: str, value: object) -> None:
        """Accept the runner's configuration without initializing a device."""


class StubJaxModule(types.ModuleType):
    __version__ = "0.11.0"
    config = StubJaxConfig()

    @staticmethod
    def default_backend() -> str:
        """Report the simulated platform without initializing JAX."""
        return "cpu"


class StubJaxlibModule(types.ModuleType):
    __version__ = "0.11.0"


class StubBackendModule(types.ModuleType):
    def __init__(self, backend: StubBackend) -> None:
        super().__init__("g.jax_backend")
        self.backend = backend
        if backend.scenario.mode == BackendMode.QUANTITATIVE:
            self.LinearJaxBackend = self.create_backend
        elif backend.scenario.mode == BackendMode.BINARY_SCORE:
            self.BinaryScoreJaxBackend = self.create_backend
        else:
            self.BinaryFirthJaxBackend = self.create_backend

    def create_backend(
        self, *, minimum_variance: float, relative_variance_tolerance: float, **options: object
    ) -> StubBackend:
        if self.backend.scenario.mode == BackendMode.BINARY_FIRTH:
            assert options["p_threshold"] == P_THRESHOLD
        else:
            assert "p_threshold" not in options
        return self.backend


def encode_bgen_variant(chromosome: str, position: int = 1, *, flip: bool = False) -> bytes:
    """Encode one uncompressed layout-2 diploid variant with four samples."""
    metadata = b"".join(
        struct.pack("<H", len(value)) + value for value in (b"variant", b"rs", chromosome.encode("ascii"))
    )
    metadata += struct.pack("<IH", position, 2) + struct.pack("<I", 1) + b"A" + struct.pack("<I", 1) + b"G"
    # Swapping the homozygote probabilities moves ALT frequency across 0.5 by one probability unit.
    pairs = [255, 0, 0, 0, 0, 255, 127, 0] if flip else [0, 0, 255, 0, 0, 255, 128, 0]
    probabilities = struct.pack("<IH", 4, 2) + bytes([2, 2, 2, 2, 2, 2, 0, 8, *pairs])
    return metadata + struct.pack("<I", len(probabilities)) + probabilities


def write_native_inputs(
    directory: Path, mode: BackendMode = BackendMode.QUANTITATIVE, variants_per_chromosome: int = 1
) -> Path:
    """Write two chromosomes so a later interruption can flush earlier results."""
    header = struct.pack("<IIII4sI", 20, 20, 2 * variants_per_chromosome, 4, b"bgen", 8)
    records = b"".join(
        encode_bgen_variant(chromosome, position, flip=mode != BackendMode.QUANTITATIVE and chromosome == "23")
        for chromosome in ("22", "23")
        for position in range(1, variants_per_chromosome + 1)
    )
    (directory / "input.bgen").write_bytes(header + records)
    (directory / "input.sample").write_text("ID_1 ID_2\n0 0\nf1 i1\nf2 i2\nf3 i3\nf4 i4\n", encoding="utf-8")
    (directory / "phenotypes.tsv").write_text(
        "FID\tIID\ttrait\nf1\ti1\t0\nf2\ti2\t1\nf3\ti3\t3\nf4\ti4\t6\n"
        if mode == BackendMode.QUANTITATIVE
        else "FID\tIID\ttrait\nf1\ti1\t1\nf2\ti2\t2\nf3\ti3\t1\nf4\ti4\t2\n",
        encoding="utf-8",
    )
    (directory / "covariates.tsv").write_text(
        "FID\tIID\tage\nf1\ti1\t1\nf2\ti2\t2\nf3\ti3\t3\nf4\ti4\t4\n",
        encoding="utf-8",
    )
    (directory / "predictions.loco").write_text(
        "FID_IID f1_i1 f2_i2 f3_i3 f4_i4\n22 0 0 0 0\n23 0 0 0 0\n",
        encoding="utf-8",
    )
    (directory / "predictions.list").write_text("trait predictions.loco\n", encoding="utf-8")
    config_path = directory / "run.toml"
    config_path.write_text(
        "[diagnostics]\ntelemetry = 'off'\n[compute]\ncpu_threads = 1\n[output]\nwriter_threads = 1\n",
        encoding="utf-8",
    )
    return config_path


def native_run_directory(directory: Path, mode: BackendMode = BackendMode.QUANTITATIVE) -> Path:
    association = "linear" if mode == BackendMode.QUANTITATIVE else "binary"
    return directory / "output.g" / f"trait_0001_trait.regenie2_{association}.run"


def native_arguments(
    directory: Path,
    mode: BackendMode = BackendMode.QUANTITATIVE,
    variants_per_chromosome: int = 1,
    p_threshold: float = P_THRESHOLD,
) -> list[str]:
    """Build the same scan for interruption and resume tests."""
    arguments = [
        "regenie",
        "--config",
        str(directory / "run.toml"),
        "--qt" if mode == BackendMode.QUANTITATIVE else "--bt",
        "--bsize",
        str(variants_per_chromosome),
        "--bgen",
        str(directory / "input.bgen"),
        "--sample",
        str(directory / "input.sample"),
        "--phenoFile",
        str(directory / "phenotypes.tsv"),
        "--phenoCol",
        "trait",
        "--covarFile",
        str(directory / "covariates.tsv"),
        "--covarCol",
        "age",
        "--pred",
        str(directory / "predictions.list"),
        "--out",
        str(directory / "output"),
    ]
    if mode == BackendMode.BINARY_FIRTH:
        arguments.extend(["--binary-fallback", "firth_approximate", "--pThresh", str(p_threshold)])
    return arguments


def run_child_scenario(scenario: CallbackScenario) -> None:
    """Run the real frontend, engine, and writers against host-only callback stubs."""
    import g._core

    backend = StubBackend(scenario)
    sys.modules["jax"] = StubJaxModule("jax")
    sys.modules["jaxlib"] = StubJaxlibModule("jaxlib")
    sys.modules["g.jax_backend"] = StubBackendModule(backend)
    write_native_inputs(scenario.directory, scenario.mode, scenario.variants_per_chromosome)
    arguments = native_arguments(scenario.directory, scenario.mode, scenario.variants_per_chromosome)
    result = g._core.cli.run(arguments)
    print(
        json.dumps(
            {
                "exit_code": result.exit_code,
                "stderr": "".join(result.stderr_chunks),
                "visited_stages": backend.visited_stages,
            },
        ),
    )


def observe_scenario(scenario: CallbackScenario) -> dict[str, object]:
    """Isolate native process-global configuration and Python signal handling."""
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            str(scenario.directory),
            scenario.stage.value,
            scenario.failure.value,
            str(scenario.occurrence),
            scenario.mode.value,
            str(scenario.variants_per_chromosome),
        ],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    observation = typing.cast("dict[str, object]", json.loads(completed.stdout))
    assert scenario.stage in typing.cast("list[str]", observation["visited_stages"])
    return observation


def read_manifest(directory: Path, mode: BackendMode = BackendMode.QUANTITATIVE) -> dict[str, object]:
    return typing.cast(
        "dict[str, object]",
        json.loads((native_run_directory(directory, mode) / "run_manifest.json").read_text(encoding="utf-8")),
    )


@pytest.mark.parametrize("stage", list(CallbackStage))
def test_backend_keyboard_interrupt_preserves_signal_status(tmp_path: Path, stage: CallbackStage) -> None:
    observed = observe_scenario(CallbackScenario(tmp_path, stage, FailureKind.KEYBOARD_INTERRUPT, 1))

    assert observed["exit_code"] == 130, observed
    assert "Interrupted by SIGINT" in typing.cast("str", observed["stderr"])
    assert "--bsize" not in typing.cast("str", observed["stderr"])
    manifest = read_manifest(tmp_path)
    assert manifest["status"] == "interrupted"
    assert manifest["interrupted_signal"] == "SIGINT"


def test_real_sigint_during_python_callback_preserves_signal_status(tmp_path: Path) -> None:
    observed = observe_scenario(CallbackScenario(tmp_path, CallbackStage.PREPARE_GROUP, FailureKind.SIGINT, 1))

    assert observed["exit_code"] == 130, observed
    assert read_manifest(tmp_path)["status"] == "interrupted"


def test_backend_interrupt_flushes_buffered_chromosome_output(tmp_path: Path) -> None:
    observed = observe_scenario(
        CallbackScenario(tmp_path, CallbackStage.PREPARE_CHROMOSOME, FailureKind.KEYBOARD_INTERRUPT, 2),
    )

    assert observed["exit_code"] == 130, observed
    manifest = read_manifest(tmp_path)
    assert manifest["status"] == "interrupted"
    assert manifest["interrupted_signal"] == "SIGINT"
    commits = typing.cast("list[dict[str, object]]", manifest["committed_chunks"])
    assert len(commits) == 1
    assert commits[0]["variant_start_index"] == 0
    assert commits[0]["variant_stop_index"] == 1
    part_files = list((native_run_directory(tmp_path) / "parts").glob("*.parquet"))
    assert len(part_files) == 1
    output_table = pq.read_table(part_files[0])
    assert output_table.num_rows == 1
    assert output_table.column("CHROM").to_pylist() == ["22"]
    assert output_table.column("CHISQ").to_pylist() == [CHI_SQUARED]
    assert output_table.column("LOG10P").to_pylist() == [LOG10_P_VALUE]


@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        (FailureKind.FLAT_BETA, "beta must be a two-dimensional matrix, got shape [1]."),
        (FailureKind.WIDE_BETA, "beta must use float32 dtype"),
        (FailureKind.WIDE_STANDARD_ERROR, "standard_error must use float32 dtype"),
        (FailureKind.NARROW_CHI_SQUARED, "chi_squared must use float64 dtype"),
        (FailureKind.NARROW_LOG10_P_VALUE, "log10_p_value must use float64 dtype"),
        (FailureKind.SHORT_LOG10_P_VALUE, "log10_p_value shape [1, 0] does not match beta shape [1, 1]"),
    ],
)
@pytest.mark.parametrize("mode", list(BackendMode))
def test_native_bridge_rejects_invalid_statistics(
    tmp_path: Path, mode: BackendMode, failure: FailureKind, expected_error: str
) -> None:
    """Reject incorrect backend arrays before committing any output."""
    observed = observe_scenario(CallbackScenario(tmp_path, CallbackStage.MATERIALIZE_BATCH, failure, 1, mode))

    assert observed["exit_code"] == 1, observed
    assert expected_error in typing.cast("str", observed["stderr"])
    assert read_manifest(tmp_path, mode)["committed_chunks"] == []
    assert not list((native_run_directory(tmp_path, mode) / "parts").glob("*.parquet"))


def test_runtime_error_text_does_not_become_an_interruption(tmp_path: Path) -> None:
    observed = observe_scenario(
        CallbackScenario(tmp_path, CallbackStage.PREPARE_CHROMOSOME, FailureKind.RUNTIME_ERROR, 1),
    )

    assert observed["exit_code"] == 1, observed
    assert "ordinary backend failure" in typing.cast("str", observed["stderr"])
    assert "Interrupted by SIGINT" not in typing.cast("str", observed["stderr"])
    assert read_manifest(tmp_path)["status"] != "interrupted"


@pytest.mark.parametrize(
    ("stage", "failure"),
    [
        (CallbackStage.PREPARE_GROUP, FailureKind.MEMORY_ERROR),
        (CallbackStage.COMPUTE_BATCH, FailureKind.XLA_OUT_OF_MEMORY),
        (CallbackStage.MATERIALIZE_BATCH, FailureKind.XLA_ALLOCATION),
    ],
)
def test_allocation_failure_preserves_detail_and_gives_one_fresh_run_hint(
    tmp_path: Path, stage: CallbackStage, failure: FailureKind
) -> None:
    """Exercise synchronous and deferred failures without allocating large buffers."""
    observed = observe_scenario(CallbackScenario(tmp_path, stage, failure, 1))

    assert observed["exit_code"] == 1, observed
    stderr = typing.cast("str", observed["stderr"])
    assert SIMULATED_ERRORS[failure] in stderr
    assert stderr.count("Check the host and GPU memory limits") == 1
    assert stderr.count("--bsize") == 1
    assert "fresh output directory" in stderr
    assert "[output] resume = false" in stderr
    assert typing.cast("list[str]", observed["visited_stages"]).count(stage) == 1
    assert read_manifest(tmp_path)["status"] not in {"completed", "interrupted"}


@pytest.mark.parametrize("failure", [FailureKind.XLA_THREADS, FailureKind.QUOTED_FAILURE])
def test_non_memory_failure_preserves_error_without_allocation_advice(tmp_path: Path, failure: FailureKind) -> None:
    """Resource exhaustion alone and quoted messages do not establish a failed allocation."""
    observed = observe_scenario(CallbackScenario(tmp_path, CallbackStage.TRANSFER_BATCH, failure, 1))

    assert observed["exit_code"] == 1, observed
    stderr = typing.cast("str", observed["stderr"])
    assert SIMULATED_ERRORS[failure] in stderr
    assert "--bsize" not in stderr


@pytest.mark.parametrize("mode", list(BackendMode))
def test_native_bridge_preserves_strided_statistics(tmp_path: Path, mode: BackendMode) -> None:
    """Inspect the physical types and logical row order of both chromosome chunks."""
    observed = observe_scenario(
        CallbackScenario(
            tmp_path, CallbackStage.MATERIALIZE_BATCH, FailureKind.NONE, 1, mode, variants_per_chromosome=3
        )
    )

    assert observed["exit_code"] == 0, observed
    manifest = read_manifest(tmp_path, mode)
    assert manifest["status"] == "completed"
    assert len(typing.cast("list[object]", manifest["committed_chunks"])) == 2
    part_files = list((native_run_directory(tmp_path, mode) / "parts").glob("*.parquet"))
    assert len(part_files) == 1
    output_table = pq.read_table(part_files[0])
    assert output_table.num_rows == 6
    assert output_table.column("CHROM").to_pylist() == ["22"] * 3 + ["23"] * 3
    assert output_table.schema.field("BETA").type == output_table.schema.field("SE").type == pa.float32()
    assert output_table.schema.field("CHISQ").type == output_table.schema.field("LOG10P").type == pa.float64()
    assert output_table.column("BETA").to_pylist() == [0.25, 1.25, 2.25] * 2
    assert output_table.column("SE").to_pylist() == [2.125, 1.125, 0.125] * 2
    assert output_table.column("CHISQ").to_pylist() == [CHI_SQUARED, CHI_SQUARED + 1e-8, CHI_SQUARED + 2e-8] * 2
    assert output_table.column("LOG10P").to_pylist() == [LOG10_P_VALUE + 2e-8, LOG10_P_VALUE + 1e-8, LOG10_P_VALUE] * 2
    method = "firth_approximate" if mode == BackendMode.BINARY_FIRTH else "score"
    assert output_table.column("CORRECTION_METHOD").to_pylist() == [method] * 6
    assert output_table.column("CORRECTION_STATUS").to_pylist() == ["success"] * 6


if __name__ == "__main__":
    run_child_scenario(
        CallbackScenario(
            Path(sys.argv[1]),
            CallbackStage(sys.argv[2]),
            FailureKind(sys.argv[3]),
            int(sys.argv[4]),
            BackendMode(sys.argv[5]),
            int(sys.argv[6]),
        ),
    )
