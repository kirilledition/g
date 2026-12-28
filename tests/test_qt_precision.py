"""Verify association precision across the native reader, JAX boundary, Parquet and strict resume."""

from __future__ import annotations

import dataclasses
import enum
import json
import math
import os
import struct
import subprocess
import sys
import typing
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

if typing.TYPE_CHECKING:
    from g.backend import contracts

SAMPLE_COUNT = 16
VARIANT_COUNT = 9
BLOCK_WIDTH = 4
STATISTICS = ("BETA", "SE", "CHISQ", "LOG10P")
ABSOLUTE_LIMIT = 2e-10

type Values = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Variant:
    """Unphased layout-2 integers, with the second homozygote implicit."""

    bits: int
    probabilities: npt.NDArray[np.int32]
    missing: npt.NDArray[np.bool_]
    reverse: bool

    @property
    def dosages(self) -> Values:
        """Compute exact dosage numerators before division and observed-mean imputation."""
        denominator = (1 << self.bits) - 1
        numerator = 2 * (denominator - self.probabilities[:, 0]) - self.probabilities[:, 1]
        dosage = numerator.astype(np.float64) / denominator
        dosage[self.missing] = np.mean(dosage[~self.missing])
        return dosage

    def encode(self, position: int) -> bytes:
        identifier = f"v{position}".encode("ascii")
        labels = b"".join(struct.pack("<H", len(value)) + value for value in (identifier, identifier, b"22"))
        alleles = (b"G", b"A") if self.reverse else (b"A", b"G")
        metadata = labels + struct.pack("<IH", position, 2) + b"".join(struct.pack("<I", 1) + item for item in alleles)
        header = struct.pack("<IHBB", SAMPLE_COUNT, 2, 2, 2)
        flags = np.where(self.missing, 0x82, 2).astype(np.uint8).tobytes()
        pairs = self.probabilities.astype("u1" if self.bits == 8 else "<u2").tobytes()
        block = header + flags + bytes([0, self.bits]) + pairs
        compressed = zlib.compress(block)
        return metadata + struct.pack("<II", len(compressed) + 4, len(block)) + compressed


def make_variant(index: int) -> Variant:
    """Pair reversed alleles, include a constant, a rare call and a fractional tail."""
    samples = np.arange(SAMPLE_COUNT, dtype=np.int32)
    bits = 16 if index in (4, 5, 8) else 8
    maximum = (1 << bits) - 1
    reverse = index in (1, 3, 5)
    group = index // 2
    first = (110 + (samples * 37 + group * 23) % 111) * (maximum // 255)
    second = (7 + (samples * 13 + group * 7) % 19) * (maximum // 255)
    if bits == 16:
        first += 79
        second += 35
    if reverse:
        first = maximum - first - second
    if index in (6, 7):
        first.fill(maximum)
        second.fill(0)
        if index == 7:
            first[3], second[3] = 0, maximum
    missing = np.zeros(SAMPLE_COUNT, dtype=np.bool_)
    if index in (2, 3, 8):
        missing[[3, 11]] = True
    probabilities = np.column_stack([first, second])
    probabilities[missing] = 0
    return Variant(bits, probabilities, missing, reverse)


@dataclass(frozen=True)
class Model:
    covariate: Values
    phenotype: Values
    prediction: Values


def make_models() -> list[Model]:
    """Include fractional text and a large covariate component in one LOCO prediction."""
    samples = np.arange(SAMPLE_COUNT, dtype=np.float64)
    covariate = (samples - 7.5) / 7.0 + (samples % 3) / 29.0
    response = (samples * 7 % 13) / 17.0 - 0.351721313161 + 0.333333333 * covariate
    prediction = (samples * 5 % 11 - 5) / 37.0
    return [
        Model(covariate, response, prediction),
        Model(covariate, response[::-1], 1024.0 + 211.0 * covariate + prediction[::-1]),
    ]


def write_inputs(directory: Path) -> None:
    """Write all files with explicit Oxford order and permuted text records."""
    header = struct.pack("<IIII4sI", 20, 20, VARIANT_COUNT, SAMPLE_COUNT, b"bgen", 9)
    records = b"".join(make_variant(index).encode(index + 1) for index in range(VARIANT_COUNT))
    (directory / "input.bgen").write_bytes(header + records)
    target, companion = make_models()
    (directory / "input.sample").write_text(
        "ID_1 ID_2\n0 0\n" + "".join(f"f{index} i{index}\n" for index in range(SAMPLE_COUNT)), encoding="utf-8"
    )
    order = range(SAMPLE_COUNT - 1, -1, -1)
    (directory / "phenotypes.tsv").write_text(
        "FID\tIID\ttarget\tcompanion\tstatus\n"
        + "".join(
            f"f{index}\ti{index}\t{target.phenotype[index]:.17g}\t{companion.phenotype[index]:.17g}\t{1 + index % 2}\n"
            for index in order
        ),
        encoding="utf-8",
    )
    (directory / "covariates.tsv").write_text(
        "FID\tIID\tage\n" + "".join(f"f{index}\ti{index}\t{target.covariate[index]:.17g}\n" for index in order),
        encoding="utf-8",
    )
    predictions = {"target": target.prediction, "companion": companion.prediction, "status": np.zeros(SAMPLE_COUNT)}
    for name, prediction in predictions.items():
        (directory / f"{name}.loco").write_text(
            "FID_IID "
            + " ".join(f"f{index}_i{index}" for index in order)
            + "\n22 "
            + " ".join(f"{prediction[index]:.17g}" for index in order)
            + "\n",
            encoding="utf-8",
        )
    (directory / "predictions.list").write_text(
        "".join(f"{name} {name}.loco\n" for name in predictions), encoding="utf-8"
    )
    device = "gpu" if os.environ.get("JAX_PLATFORMS") == "cuda" else "cpu"
    config = (
        f"[diagnostics]\ntelemetry = 'off'\n[compute]\ndevice = '{device}'\ncpu_threads = 1\n"
        f"jax_cache_dir = {json.dumps(str(directory / 'cache'))}\n[output]\nwriter_threads = 1\n"
    )
    (directory / "run.toml").write_text(config, encoding="utf-8")
    (directory / "resume.toml").write_text(config + "resume = true\n", encoding="utf-8")


def reference(model: Model, dosage: Values) -> Values:
    """Fit intercept and slope directly, with the full adjusted phenotype norm."""
    axis = model.covariate - np.mean(model.covariate)

    def residual(values: Values) -> Values:
        centered = values - np.mean(values)
        return centered - axis * ((centered @ axis) / (axis @ axis))

    degrees = SAMPLE_COUNT - 2
    phenotype = residual(model.phenotype)
    adjusted = phenotype - math.sqrt(float(phenotype @ phenotype) / degrees) * model.prediction
    genotype = residual(dosage)
    denominator = float(genotype @ genotype)
    if denominator == 0.0:
        return np.full(4, np.nan)
    variance = float(adjusted @ adjusted) / degrees
    coefficient = float(genotype @ adjusted) / denominator
    error = math.sqrt(variance / denominator)
    statistic = (coefficient / error) ** 2
    return np.array([coefficient, error, statistic, -math.log10(math.erfc(math.sqrt(statistic / 2.0)))])


def test_fixture_distinguishes_float32_round_trips() -> None:
    """A rounded design, prediction or dosage cannot reproduce even the first reference row."""
    model = make_models()[0]
    dosage = make_variant(0).dosages
    expected = reference(model, dosage)
    for field in dataclasses.fields(model):
        values = typing.cast("Values", getattr(model, field.name))
        rounded = dataclasses.replace(model, **{field.name: values.astype(np.float32).astype(np.float64)})
        assert np.max(np.abs(reference(rounded, dosage) - expected)) > ABSOLUTE_LIMIT, field.name
    assert np.max(np.abs(reference(model, dosage.astype(np.float32).astype(np.float64)) - expected)) > ABSOLUTE_LIMIT


class Analysis(enum.StrEnum):
    """Use separate output directories for each association precision policy."""

    LINEAR = "linear"
    SCORE = "binary"
    FIRTH = "firth"


def run_native(
    directory: Path, *, analysis: Analysis = Analysis.LINEAR, resume: bool = False, error: str | None = None
) -> None:
    import g._core

    config = "resume.toml" if resume else "run.toml"
    binary = analysis is not Analysis.LINEAR
    fallback = ["--binary-fallback", "firth_approximate", "--pThresh", "0.625"] if analysis is Analysis.FIRTH else []
    columns = ["--phenoCol", "status"] if binary else ["--phenoCol", "target", "--phenoCol", "companion"]
    result = g._core.cli.run(
        [
            "regenie",
            "--config",
            str(directory / config),
            "--bt" if binary else "--qt",
            *fallback,
            "--bsize",
            str(BLOCK_WIDTH),
            "--bgen",
            str(directory / "input.bgen"),
            "--sample",
            str(directory / "input.sample"),
            "--phenoFile",
            str(directory / "phenotypes.tsv"),
            *columns,
            "--covarFile",
            str(directory / "covariates.tsv"),
            "--covarCol",
            "age",
            "--pred",
            str(directory / "predictions.list"),
            "--out",
            str(directory / analysis.value),
        ]
    )
    message = "".join(result.stderr_chunks)
    if error is None:
        assert result.exit_code == 0, message
    else:
        assert result.exit_code != 0 and error in message, message


def read_table(directory: Path, *, analysis: Analysis = Analysis.LINEAR) -> pa.Table:
    """Validate manifest precision independently of physical Parquet column types."""
    manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert len(manifest["committed_chunks"]) == 3
    assert manifest["output_schema_version"] == {Analysis.SCORE: 0, Analysis.LINEAR: 1, Analysis.FIRTH: 2}[analysis]
    plan = manifest["execution_plan"]
    assert plan["score_dtype"] == ("float64" if analysis is Analysis.LINEAR else "float32")
    assert plan["output_writer"]["result_statistic_dtype"] == ("float32" if analysis is Analysis.SCORE else "float64")
    if analysis is Analysis.LINEAR:
        assert plan["genotype_summary_policy"] == "float64_moments_exact_constant_dosage_v2"
        assert plan["jax_policy"]["linear_loco_policy"] == "scaled_prediction_full_null_variance_v1"
    else:
        assert plan["genotype_summary_policy"] == "float64_moments_exact_constant_dosage_until_float32_boundary_v2"
    tables = []
    for part in sorted((directory / "parts").glob("*.parquet")):
        table = pq.read_table(part)
        assert table.schema.field("A1FREQ").type == table.schema.field("INFO").type == pa.float32()
        for name in STATISTICS:
            assert table.schema.field(name).type == (pa.float32() if analysis is Analysis.SCORE else pa.float64())
        tables.append(table)
    result = pa.concat_tables(tables)
    assert result["GENPOS"].to_pylist() == list(range(1, VARIANT_COUNT + 1))
    return result


def check_statistics(table: pa.Table, model: Model) -> Values:
    """Read the physical file, including the padded last block and monomorphic row."""
    observed = np.column_stack([table[name].to_numpy() for name in STATISTICS])
    assert observed.dtype == np.float64
    for index, row in enumerate(observed):
        variant = make_variant(index)
        assert table["ID"][index].as_py() == f"v{index + 1}"
        assert table["ALLELE0"][index].as_py() == ("G" if variant.reverse else "A")
        assert table["ALLELE1"][index].as_py() == ("A" if variant.reverse else "G")
        assert table["N"][index].as_py() == np.count_nonzero(~variant.missing)
        dosage = variant.dosages
        observed_dosage = dosage[~variant.missing]
        frequency = np.mean(observed_dosage) / 2
        assert table["A1FREQ"][index].as_py() == np.float32(frequency)
        assert table["CORRECTION_METHOD"][index].as_py() == "score"
        assert table["CORRECTION_STATUS"][index].as_py() == ("failed" if index == 6 else "success")
        expected = reference(model, dosage)
        if index == 6:
            assert np.isnan(row).all()
            assert table["INFO"][index].as_py() is None
            continue
        information = min(1.0, np.var(observed_dosage) / (2 * frequency * (1 - frequency)))
        assert table["INFO"][index].as_py() == np.float32(information)
        assert np.all(np.abs(row - expected) < ABSOLUTE_LIMIT), (index, row, expected)
    for forward in (0, 2, 4):
        reverse = forward + 1
        assert table["A1FREQ"][forward].as_py() < 0.5 < table["A1FREQ"][reverse].as_py()
        assert np.all(np.abs(observed[forward] - observed[reverse] * [-1, 1, 1, 1]) < ABSOLUTE_LIMIT)
    # A widened binary32 result has the expected schema but fails this bit-level check.
    for row in (observed[0], observed[-1]):
        assert np.all(row != row.astype(np.float32).astype(np.float64))
    return observed


@dataclass
class MaterializationLog:
    """Instrument the actual materializer before the PyO3 conversion and asynchronous writer."""

    matrices: list[Values]
    selections: list[list[int] | None]

    def record(
        self,
        result: contracts.DeviceAssociationBatch,
        active_traits: npt.NDArray[np.int32] | None,
        logical_count: int,
    ) -> contracts.HostMaterializedAssociationBatch:
        from g.backend import materialization

        expected_device = "gpu" if os.environ.get("JAX_PLATFORMS") == "cuda" else "cpu"
        device = result.association
        for field in [device.beta, device.standard_error, device.chi_squared, device.log10_p_value]:
            assert field.dtype == np.float64
            assert {location.platform for location in field.devices()} == {expected_device}
        batch = materialization.materialize_batch(result, active_traits, logical_count)
        values = batch.association
        columns = [values.beta, values.standard_error, values.chi_squared, values.log10_p_value]
        assert all(column.dtype == np.float64 for column in columns)
        self.matrices.append(np.stack(columns, axis=-1, dtype=np.float64, casting="no"))
        self.selections.append(None if active_traits is None else active_traits.tolist())
        return batch

    def check(self, saved: list[Values], selection: list[int] | None) -> None:
        assert self.selections == [selection] * 3
        assert [matrix.shape[1] for matrix in self.matrices] == [BLOCK_WIDTH, BLOCK_WIDTH, 1]
        delivered = np.concatenate(self.matrices, axis=1)
        written = np.stack(saved)
        finite = np.isfinite(delivered)
        np.testing.assert_array_equal(np.isnan(delivered), np.isnan(written))
        np.testing.assert_array_equal(delivered[finite].view(np.uint64), written[finite].view(np.uint64))
        self.matrices.clear()
        self.selections.clear()


def incompatible_resume(directory: Path, run: Path) -> None:
    """Reject a v0 manifest and a valid commit footer accompanied by the wrong statistic types."""
    manifest_path = run / "run_manifest.json"
    contents = manifest_path.read_bytes()
    manifest = json.loads(contents)
    manifest["output_schema_version"] = 0
    old_contents = json.dumps(manifest).encode()
    manifest_path.write_bytes(old_contents)
    run_native(directory, resume=True, error="output_schema_version")
    assert manifest_path.read_bytes() == old_contents
    manifest_path.write_bytes(contents)

    part = next((run / "parts").glob("*.parquet"))
    current_part = part.read_bytes()
    table = pq.read_table(part)
    footer = pq.read_metadata(part).metadata
    keys = (b"g.output.chunk_commits", b"g.output.execution_plan_hash")
    schema = pa.schema(
        [field.with_type(pa.float32()) if field.name in STATISTICS else field for field in table.schema],
        metadata={key: footer[key] for key in keys},
    )
    pq.write_table(table.cast(schema), part)
    old_part = part.read_bytes()
    run_native(directory, resume=True, error="incompatible schema")
    assert part.read_bytes() == old_part
    assert manifest_path.read_bytes() == contents
    part.write_bytes(current_part)
    run_native(directory, resume=True)


def verify_run(directory: Path) -> None:
    """Exercise the real backend in a fresh process with consistent native and JAX policies."""
    import g.jax_backend

    target = directory / "linear.g/trait_0001_target.regenie2_linear.run"
    companion = directory / "linear.g/trait_0002_companion.regenie2_linear.run"
    models = make_models()
    observer = MaterializationLog([], [])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(g.jax_backend.LinearJaxBackend, "materialize_batch", staticmethod(observer.record))
        run_native(directory)
        target_values = check_statistics(read_table(target), models[0])
        companion_values = check_statistics(read_table(companion), models[1])
        observer.check([target_values, companion_values], None)
        # Model the second writer being interrupted before its first commit.
        (companion / "parts").rename(directory / "original")
        (companion / "parts").mkdir()
        manifest_path = companion / "run_manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest.update(status="interrupted", interrupted_signal="SIGINT", committed_chunks=[])
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        run_native(directory, resume=True)
        np.testing.assert_array_equal(check_statistics(read_table(target), models[0]), target_values)
        resumed = check_statistics(read_table(companion), models[1])
        np.testing.assert_array_equal(resumed, companion_values)
        observer.check([resumed], [1])
        incompatible_resume(directory, companion)
        assert not observer.matrices

    run_native(directory, analysis=Analysis.SCORE)
    score = read_table(directory / "binary.g/trait_0001_status.regenie2_binary.run", analysis=Analysis.SCORE)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(g.jax_backend.BinaryFirthJaxBackend, "materialize_batch", staticmethod(observer.record))
        run_native(directory, analysis=Analysis.FIRTH)
    firth = read_table(directory / "firth.g/trait_0001_status.regenie2_binary.run", analysis=Analysis.FIRTH)
    statistics = np.column_stack([firth[name].to_numpy() for name in STATISTICS])
    observer.check([statistics], None)
    candidates = score["LOG10P"].to_numpy() > -math.log10(0.625)
    np.testing.assert_array_equal(np.asarray(firth["CORRECTION_METHOD"].to_pylist()) == "firth_approximate", candidates)
    assert candidates.any() and not candidates.all()
    original = np.column_stack([score[name].to_numpy() for name in STATISTICS])
    np.testing.assert_array_equal(statistics[~candidates], original[~candidates])
    corrected = statistics[candidates & np.isfinite(statistics).all(axis=1)]
    assert np.any(corrected != corrected.astype(np.float32).astype(np.float64), axis=0).all()


def test_native_qt_precision_and_resume(tmp_path: Path) -> None:
    """Preserve quantitative binary64 results across full, tail and partial-resume batches."""
    write_inputs(tmp_path)
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=360,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


if __name__ == "__main__":
    verify_run(Path(sys.argv[1]))
