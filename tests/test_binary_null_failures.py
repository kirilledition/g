"""Check per-phenotype null-model failures through the production CLI and resume."""

from __future__ import annotations

import enum
import json
import os
import typing

import numpy as np
import polars as pl
import pytest

import g._core
import g.jax_backend
import tests.test_firth_allele_symmetry as binary_fixture

if typing.TYPE_CHECKING:
    import collections.abc
    from pathlib import Path


class NullModel(enum.StrEnum):
    """Identify the one model whose iteration budget is exhausted."""

    LOGISTIC = "logistic"
    FIRTH = "firth"


def write_inputs(directory: Path, candidate_count: int, *, two_chromosomes: bool = False) -> None:
    """Select zero, one or both variants at the same score threshold in both healthy fits."""
    associated = [(204, 51)] * 120 + [(255, 0)] * 80
    unassociated = [(204, 51)] * 26 + [(255, 0)] * 152 + [(204, 51)] * 22
    variants = [
        binary_fixture.encode_variant(
            f"case{index}".encode(), 100001 + index, b"A", b"G", associated if index < candidate_count else unassociated
        )
        for index in range(2)
    ]
    if two_chromosomes:
        variants[0] = variants[0].replace(b"\x02\x0022", b"\x02\x0021", 1)
    binary_fixture.write_binary_inputs(directory, variants)
    # Changing one case with nonzero covariate makes both null fits require
    # iterations for nominal. Strong retains an exact solution at the origin.
    traits = directory / "traits.tsv"
    contents = traits.read_text(encoding="utf-8")
    traits.write_text(contents.replace("S0001\t2\t2", "S0001\t1\t2", 1), encoding="utf-8")


def run_binary(
    directory: Path, model: NullModel | None, *, warn: bool, resume: bool = False, score_only: bool = False
) -> g._core.cli.NativeCliRunResult:
    """Use the real solvers and unchanged tolerances, shortening one iteration budget."""
    iteration_limit = ""
    if model == NullModel.LOGISTIC:
        iteration_limit = "binary_null_maximum_iterations = 1"
    elif model == NullModel.FIRTH:
        iteration_limit = "null_firth_maximum_iterations = 1\nnull_firth_fallback_iteration_multiplier = 1"
    output = directory / ("reference" if model is None else "output")
    config = directory / "run.toml"
    config.write_text(
        f"""[input]
bgen = {json.dumps(str(directory / "flip.bgen"))}
sample = {json.dumps(str(directory / "flip.sample"))}
pheno_file = {json.dumps(str(directory / "traits.tsv"))}
pheno_columns = ["nominal", "strong"]
covar_file = {json.dumps(str(directory / "covariates.tsv"))}
covar_columns = ["balance"]
pred = {json.dumps(str(directory / "pred.list"))}

[trait]
trait_type = "binary"
bsize = 2

[binary]
fallback_method = "{"score_only" if score_only else "firth_approximate"}"
{"" if score_only else "p_threshold = 0.1"}

[compute]
device = {json.dumps(os.environ.get("G_REGENIE_PARITY_DEVICE", "cpu"))}
firth_batch_size = 2
firth_candidate_capacity = 4
null_logistic_nonconvergence_policy = "{"warn" if warn else "fail"}"
{iteration_limit}

[output]
out = {json.dumps(str(output))}
output_run_directory = {json.dumps(str(output))}
writer_threads = 1
resume = {json.dumps(resume)}

[diagnostics]
telemetry = "off"
""",
        encoding="utf-8",
    )
    return g._core.cli.run(["regenie", "--config", str(config)])


def read_manifest(run: Path) -> dict[str, object]:
    """Load the per-phenotype manifest even for an interrupted or failed run."""
    return typing.cast("dict[str, object]", json.loads((run / "run_manifest.json").read_text(encoding="utf-8")))


def check_phenotype(run: Path, expected_methods: list[str], failed_count: int) -> pl.DataFrame:
    """Verify method, status and all statistics of each production Parquet row."""
    observed = pl.read_parquet(run / "parts" / "*.parquet").sort("GENPOS")
    assert observed["CORRECTION_METHOD"].to_list() == expected_methods
    assert observed["CORRECTION_STATUS"].to_list() == ["failed"] * failed_count + ["success"] * (2 - failed_count)
    statistics = observed.select("BETA", "SE", "CHISQ", "LOG10P").to_numpy()
    assert np.all(np.isnan(statistics[:failed_count]))
    assert np.all(np.isfinite(statistics[failed_count:]))
    return observed


@pytest.mark.parametrize("model", list(NullModel))
@pytest.mark.parametrize("candidate_count", [0, 1, 2])
def test_warn_preserves_usable_rows(tmp_path: Path, model: NullModel, candidate_count: int) -> None:
    """A failed logistic null invalidates all its scores, a failed Firth null only its candidates."""
    write_inputs(tmp_path, candidate_count)
    baseline = run_binary(tmp_path, None, warn=False)
    assert baseline.exit_code == 0, baseline.stderr_chunks
    result = run_binary(tmp_path, model, warn=True)
    assert result.exit_code == 0, result.stderr_chunks
    nominal = tmp_path / "output" / "trait_0001_nominal.regenie2_binary.run"
    strong = tmp_path / "output" / "trait_0002_strong.regenie2_binary.run"
    assert read_manifest(nominal)["null_model_failures"] == [{"chromosome": "22", "model": model.value}]
    assert "null_model_failures" not in read_manifest(strong)
    methods = ["firth_approximate"] * candidate_count + ["score"] * (2 - candidate_count)
    nominal_reference = check_phenotype(tmp_path / "reference" / nominal.name, methods, 0)
    strong_reference = check_phenotype(tmp_path / "reference" / strong.name, methods, 0)
    assert check_phenotype(strong, methods, 0).equals(strong_reference)
    if model == NullModel.LOGISTIC:
        check_phenotype(nominal, ["score", "score"], 2)
    else:
        observed = check_phenotype(nominal, methods, candidate_count)
        assert observed.slice(candidate_count).equals(nominal_reference.slice(candidate_count))


@pytest.mark.parametrize("model", list(NullModel))
@pytest.mark.parametrize("candidate_count", [0, 1, 2])
def test_fail_stops_before_candidate_selection(tmp_path: Path, model: NullModel, candidate_count: int) -> None:
    """Reject the whole affected group before writing its first chromosome."""
    write_inputs(tmp_path, candidate_count)
    result = run_binary(tmp_path, model, warn=False)
    assert result.exit_code == 1, result.stderr_chunks
    expected = f"binary null {model.value} model did not converge for chromosome 22: nominal."
    assert expected in "".join(result.stderr_chunks).lower()
    nominal = tmp_path / "output" / "trait_0001_nominal.regenie2_binary.run"
    assert read_manifest(nominal)["null_model_failures"] == [{"chromosome": "22", "model": model.value}]
    assert not list((tmp_path / "output").rglob("*.parquet"))


def test_score_only_records_logistic_failure(tmp_path: Path) -> None:
    """Preserve the logistic failure diagnostic when Firth is disabled."""
    write_inputs(tmp_path, 1)
    result = run_binary(tmp_path, NullModel.LOGISTIC, warn=True, score_only=True)
    assert result.exit_code == 0, result.stderr_chunks
    nominal = tmp_path / "output" / "trait_0001_nominal.regenie2_binary.run"
    assert read_manifest(nominal)["null_model_failures"] == [{"chromosome": "22", "model": "logistic"}]
    check_phenotype(nominal, ["score", "score"], 2)
    check_phenotype(tmp_path / "output" / "trait_0002_strong.regenie2_binary.run", ["score", "score"], 0)


def interrupt_second_call[**Parameters, Result](
    function: collections.abc.Callable[Parameters, Result],
) -> collections.abc.Callable[Parameters, Result]:
    """Interrupt on the second chromosome so resume must skip the committed first one."""
    call_count = 0

    def wrapped(*arguments: Parameters.args, **keywords: Parameters.kwargs) -> Result:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise KeyboardInterrupt
        return function(*arguments, **keywords)

    return wrapped


@pytest.mark.parametrize("model", list(NullModel))
def test_resume_keeps_earlier_null_failure(tmp_path: Path, model: NullModel, monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain both the committed diagnostic and any new failure in the resumed run."""
    write_inputs(tmp_path, 0, two_chromosomes=True)
    backend = g.jax_backend.BinaryFirthJaxBackend
    with monkeypatch.context() as interruption:
        interruption.setattr(backend, "prepare_chromosome", interrupt_second_call(backend.prepare_chromosome))
        interrupted = run_binary(tmp_path, model, warn=True)
    assert interrupted.exit_code == 130, interrupted.stderr_chunks
    nominal = tmp_path / "output" / "trait_0001_nominal.regenie2_binary.run"
    first_manifest = read_manifest(nominal)
    assert first_manifest["status"] == "interrupted"
    assert first_manifest["committed_chunks"]
    first_failure = {"model": model.value, "chromosome": "21"}
    assert first_manifest["null_model_failures"] == [first_failure]

    resumed = run_binary(tmp_path, model, warn=True, resume=True)
    assert resumed.exit_code == 0, resumed.stderr_chunks
    final_manifest = read_manifest(nominal)
    assert final_manifest["status"] == "completed"
    assert final_manifest["null_model_failures"] == [first_failure, {"model": model.value, "chromosome": "22"}]
    check_phenotype(nominal, ["score", "score"], 2 if model == NullModel.LOGISTIC else 0)
