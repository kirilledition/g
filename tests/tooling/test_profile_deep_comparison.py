"""Check CLI timing boundaries and the eligibility of profile comparisons."""

from __future__ import annotations

import copy
import dataclasses
import json
import shutil
import sys
import types
import typing
from pathlib import Path

import polars as pl
import pytest

from tooling.profile_deep import application, artifacts, commands, comparison, execution, models, reports, trials
from tooling.workbench import demo


def test_measured_cli_evidence_on_cpu(tmp_path: Path) -> None:
    """Exercise the installed CLI, telemetry-off diagnostic event and on-disk evidence."""
    executable = Path(sys.executable).with_name("g")
    if not executable.is_file():
        pytest.skip("The native g CLI is not installed in this Python environment.")
    root = tmp_path / "fixture"
    demo.create_demo_bundle(root)
    phenotype = root / "phenotypes.tsv"
    phenotype.write_text(phenotype.read_text().replace("quantitative", "phenotype_continuous"))
    covariates = root / "covariates.tsv"
    rows = covariates.read_text().splitlines()
    covariates.write_text(rows[0] + "\tsex\n" + "".join(f"{row}\t{index % 2}\n" for index, row in enumerate(rows[1:])))
    predictions = root / "qt.list"
    predictions.write_text(f"phenotype_continuous {root / 'synthetic.loco'}\n")
    paths = types.SimpleNamespace(
        bgen_path=root / "synthetic.bgen",
        sample_path=root / "synthetic.sample",
        covariate_path=covariates,
        continuous_phenotype_path=phenotype,
        regenie_qt_prediction_list_path=predictions,
    )
    trial = trials.run_g_trial(
        name="headline_g_quantitative_cpu_trial00",
        baseline_paths=paths,
        candidate=models.Step2Candidate(
            trait_type="quantitative",
            device="cpu",
            chunk_size=16,
            output_writer_thread_count=1,
            rayon_thread_count=1,
            firth_batch_size=None,
        ),
        output_directory=tmp_path,
        log_directory=tmp_path,
        cache_directory=tmp_path / "cache",
        emit_stage_timings=False,
    )
    assert trial.command_arguments[:2] == [str(executable), "regenie"]
    assert trial.status == "success", trial.notes
    assert trial.output_row_count == demo.VARIANT_COUNT
    assert trial.input_sha256 and "loco:phenotype_continuous" in trial.input_sha256
    assert comparison.verified_device(trial), trial.device_diagnostics


def test_cli_process_includes_import_and_shutdown_delays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An inner compute timer must never replace the full child-process measurement."""
    child = [sys.executable, "-c", "import time; time.sleep(.05); print('compute'); time.sleep(.05)"]
    monkeypatch.setattr(commands, "build_measured_command", lambda **arguments: child)
    metadata = application.GTrialApplicationMetadata(
        wall_time_seconds=0.001,
        output_row_count=1,
        output_path="out.parquet",
        application_output_run_directory="out.run",
        profile_summary_path=None,
        device_diagnostics=None,
        child_reported_cache_directory=None,
    )
    monkeypatch.setattr(application, "collect_g_trial_application_metadata", lambda **arguments: metadata)
    native = trials.run_g_trial(
        name="native",
        baseline_paths=None,
        candidate=models.Step2Candidate(
            trait_type="quantitative",
            device="cpu",
            chunk_size=16,
            output_writer_thread_count=1,
            rayon_thread_count=1,
            firth_batch_size=None,
        ),
        output_directory=tmp_path,
        log_directory=tmp_path,
        cache_directory=tmp_path / "cache",
        emit_stage_timings=False,
    )
    reference = execution.run_logged_command(
        name="reference",
        implementation="regenie",
        trait_type="quantitative",
        device="external_cpu",
        command_arguments=child,
        environment_overrides={},
        log_directory=tmp_path,
    )
    for trial in (native, reference):
        assert trial.status == "success"
        assert trial.wall_time_seconds == trial.process_wall_time_seconds
        assert trial.wall_time_seconds is not None and trial.wall_time_seconds >= 0.1


def test_input_hashes_cover_mutable_loco(tmp_path: Path) -> None:
    """Modifying a same-sized LOCO must change the digest even with coarse file timestamps."""
    loco_path = tmp_path / "trait.loco"
    loco_path.write_text("old")
    arguments: list[str] = []
    for flag in ("--bgen", "--sample", "--phenoFile", "--covarFile", "--pred"):
        path = tmp_path / flag
        path.write_text("trait trait.loco" if flag == "--pred" else "input")
        arguments.extend([flag, str(path)])
    before = execution.headline_input_hashes(arguments)
    loco_path.write_text("new")
    after = execution.headline_input_hashes(arguments)
    assert before and after and before["loco:trait"] != after["loco:trait"]


@pytest.fixture
def measurements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[models.AggregateResult]:
    """Build a matching, one-row upstream text and native Parquet series."""
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    table = pl.DataFrame(
        {
            "CHROM": ["22"],
            "GENPOS": [10],
            "ID": ["rs1"],
            "ALLELE0": ["A"],
            "ALLELE1": ["G"],
            "N": [100],
            "A1FREQ": [0.2],
            "BETA": [0.1],
            "SE": [0.1],
            "CHISQ": [1.0],
            "LOG10P": [0.5],
        }
    )
    upstream = tmp_path / "reference.regenie"
    table.with_columns(TEST=pl.lit("ADD")).write_csv(upstream, separator=" ")
    (tmp_path / "reference.log").write_text(" * # threads        : [2]\n")
    run_directory = tmp_path / "native.g" / "trait.run"
    part = run_directory / "parts" / "part.parquet"
    part.parent.mkdir(parents=True)
    table.with_columns(CORRECTION_METHOD=pl.lit("score"), CORRECTION_STATUS=pl.lit("success")).write_parquet(part)
    event = {
        "requested_device": "gpu",
        "jax_platform": "cuda",
        "genotype_format": "packed8",
        "decoder": "nvcomp",
        "processed_chunk_count": 1,
        "host_decode_count": 0,
        "nvcomp_decode_count": 1,
        "shared_source_decode_count": 0,
        "firth_components": "not_applicable",
        "decoder_fallback_reason": None,
        "firth_fallback_reason": None,
        "firth_candidate_count": 0,
    }
    log = tmp_path / "stderr.log"
    log.write_text(f'\x1b[2mg_event\x1b[0m="association_execution_summary" g_fields={json.dumps(event)}\n')
    diagnostics = {
        "configured_device": "gpu",
        "gpu_genotype_format": "packed8",
        "association_backend": "jax_packed8",
        "resume": False,
        "telemetry": "off",
        "committed_chunk_count": 1,
        "execution": application.read_execution_summary(str(log)),
    }
    results: list[models.AggregateResult] = []
    for implementation in ("regenie", "g"):
        native = implementation == "g"
        name = "headline_g_quantitative_gpu" if native else "headline_regenie_quantitative"
        trial = models.TrialResult(
            name=f"{name}_trial00",
            implementation=implementation,
            trait_type="quantitative",
            device="gpu" if native else "external_cpu",
            status="success",
            wall_time_seconds=1.0 if native else 2.0,
            process_wall_time_seconds=1.0 if native else 2.0,
            output_row_count=1,
            stdout_log_path="stdout.log",
            stderr_log_path=str(log),
            command_arguments=[
                implementation,
                "--qt",
                "--out",
                str(tmp_path / "reference"),
                *([] if native else ["--ref-first", "--threads", "2"]),
            ],
            environment_overrides={},
            output_path=str(part if native else upstream),
            application_output_run_directory=str(run_directory) if native else None,
            device_diagnostics=diagnostics if native else None,
            cpu_affinity=(0, 1),
            input_sha256={"loco:trait": "digest"},
        )
        results.append(
            trials.aggregate_trial_results(
                name=name,
                implementation=implementation,
                trait_type=trial.trait_type,
                device=trial.device,
                warmup_count=0,
                trial_results=[trial],
            )
        )
    return results


def add_warmups(measurements: list[models.AggregateResult], directory: Path) -> None:
    """Give each arm a separate warmup output and a deliberately longer process time."""
    directory.mkdir()
    for index, result in enumerate(measurements):
        trial = result.trials[0]
        assert trial.output_path
        output = Path(trial.output_path)
        arguments = trial.command_arguments.copy()
        prefix_index = arguments.index("--out") + 1
        prefix = Path(arguments[prefix_index])
        arguments[prefix_index] = str(directory / prefix.name)
        run_directory = None
        if trial.application_output_run_directory:
            source = Path(trial.application_output_run_directory)
            run_directory = directory / source.name
            shutil.copytree(source, run_directory)
            warmup_output = run_directory / output.relative_to(source)
        else:
            shutil.copyfile(prefix.with_suffix(".log"), directory / prefix.with_suffix(".log").name)
            warmup_output = directory / output.name
            shutil.copyfile(output, warmup_output)
        warmup = dataclasses.replace(
            trial,
            name=f"{result.name}_warmup00",
            wall_time_seconds=99.0,
            process_wall_time_seconds=99.0,
            command_arguments=arguments,
            output_path=str(warmup_output),
            application_output_run_directory=str(run_directory) if run_directory else None,
            device_diagnostics=copy.deepcopy(trial.device_diagnostics),
        )
        measurements[index] = dataclasses.replace(result, warmup_count=1, warmup_trials=[warmup])


def test_warmup_parity_excludes_warmup_times(tmp_path: Path, measurements: list[models.AggregateResult]) -> None:
    """A wrong warmup key invalidates the comparison even when all measured rows match."""
    add_warmups(measurements, tmp_path / "warmup")
    checks: dict[str, dict[str, object]] = {}
    comparisons = reports.build_runtime_comparisons(measurements, parity_checks=checks)
    assert comparisons["headline_g_quantitative_gpu_vs_regenie_quantitative"]["speedup_ratio"] == 2.0
    native = measurements[1]
    warmup_name = native.warmup_trials[0].name
    assert set(checks) == {warmup_name, native.trials[0].name}
    assert all(check["status"] == "passed" for check in checks.values())

    reference = measurements[0].warmup_trials[0]
    assert reference.output_path
    output = Path(reference.output_path)
    output.write_text(output.read_text().replace("rs1", "rs2"))
    notes = models.RuntimeComparisonNotes(unsupported=[], failed=[])
    assert reports.build_runtime_comparisons(measurements, notes=notes, parity_checks=checks) == {}
    assert f"{warmup_name} failed strict output parity" in notes.failed[0]
    assert set(checks) == {warmup_name}
    assert checks[warmup_name]["status"] == "failed"


def test_changed_composite_key_blocks_ratio(measurements: list[models.AggregateResult]) -> None:
    """Only matching outputs and complete, uninstrumented process series permit ratios."""
    checks: dict[str, dict[str, object]] = {}
    comparisons = reports.build_runtime_comparisons(measurements, parity_checks=checks)
    assert comparisons["headline_g_quantitative_gpu_vs_regenie_quantitative"]["speedup_ratio"] == 2.0
    assert reports.build_runtime_comparisons(measurements, smoke=True) == {}
    output = measurements[1].trials[0].output_path
    assert output
    table = pl.read_parquet(output)
    table.with_columns(ID=pl.lit("rs2")).write_parquet(output)
    assert reports.build_runtime_comparisons(measurements, parity_checks=checks) == {}
    assert checks[measurements[1].trials[0].name]["status"] == "failed"


@pytest.mark.parametrize(
    "override",
    [
        {"name": "headline_g_quantitative_gpu_warmup00"},
        {"cpu_affinity": ()},
        {"cpu_affinity": (1,)},
        {"input_sha256": {"loco:trait": "changed"}},
        {"wall_time_seconds": 0.01},
        {"command_arguments": ["regenie", "--extract", "subset"]},
        {"command_arguments": ["g", "regenie", "--bt"]},
        {"command_arguments": ["g", "regenie", "--qt", "--bt"]},
        {"status": "failed"},
        {"stage_timing_path": "diagnostic.json"},
        {"device_diagnostics": None},
    ],
)
def test_ineligible_trial(measurements: list[models.AggregateResult], override: dict[str, typing.Any]) -> None:
    """Refuse a ratio even when a stale aggregate still looks successful."""
    trial = measurements[1].trials[0]
    measurements[1].trials[0] = dataclasses.replace(trial, **override)
    notes = models.RuntimeComparisonNotes(unsupported=[], failed=[])
    assert reports.build_runtime_comparisons(measurements, notes=notes) == {}
    assert notes.failed


@pytest.mark.parametrize(
    "override",
    [
        {"jax_platform": "cpu"},
        {"processed_chunk_count": 0},
        {"processed_chunk_count": True},
        {"host_decode_count": 1},
        {"host_decode_count": False},
        {"nvcomp_decode_count": 0},
        {"nvcomp_decode_count": 1.0},
        {"shared_source_decode_count": 1},
        {"firth_candidate_count": 1},
        {"firth_candidate_count": False},
        {"decoder_fallback_reason": "unsupported"},
    ],
)
def test_invalid_route_or_resume(measurements: list[models.AggregateResult], override: dict[str, object]) -> None:
    """A requested GPU alone cannot establish execution or fresh work."""
    diagnostics = measurements[1].trials[0].device_diagnostics
    assert diagnostics
    diagnostics["execution"].update(override)
    assert reports.build_runtime_comparisons(measurements) == {}


@pytest.mark.parametrize(
    "field", ["host_decode_count", "nvcomp_decode_count", "shared_source_decode_count", "firth_candidate_count"]
)
def test_incomplete_execution_summary(measurements: list[models.AggregateResult], field: str) -> None:
    """Even a zero count needs explicit evidence."""
    diagnostics = measurements[1].trials[0].device_diagnostics
    assert diagnostics
    del diagnostics["execution"][field]
    assert reports.build_runtime_comparisons(measurements) == {}


def test_decoder_must_match_input_format(measurements: list[models.AggregateResult]) -> None:
    """Consistent labels alone do not make a dosage run eligible for nvCOMP timing."""
    diagnostics = measurements[1].trials[0].device_diagnostics
    assert diagnostics
    diagnostics.update(gpu_genotype_format="dosage", association_backend="jax_dosage")
    diagnostics["execution"]["genotype_format"] = "dosage"
    assert reports.build_runtime_comparisons(measurements) == {}


def test_decoder_must_cover_every_committed_chunk(measurements: list[models.AggregateResult]) -> None:
    """A single-phenotype run must account for all chunks on one path."""
    trial = measurements[1].trials[0]
    diagnostics = trial.device_diagnostics
    assert diagnostics
    diagnostics["committed_chunk_count"] = True
    assert not comparison.verified_device(trial)
    diagnostics["committed_chunk_count"] = 3
    diagnostics["execution"].update(processed_chunk_count=3, nvcomp_decode_count=2)
    assert not comparison.verified_device(trial)
    diagnostics["execution"]["nvcomp_decode_count"] = 3
    assert comparison.verified_device(trial)
    diagnostics.update(configured_device="cpu", gpu_genotype_format="dosage", association_backend="jax_dosage")
    diagnostics["execution"].update(
        requested_device="cpu", jax_platform="cpu", genotype_format="dosage", decoder="host"
    )
    cpu_trial = dataclasses.replace(trial, device="cpu")
    assert not comparison.verified_device(cpu_trial)
    diagnostics["execution"].update(nvcomp_decode_count=0, host_decode_count=3)
    assert comparison.verified_device(cpu_trial)


@pytest.mark.parametrize("reported", ["", " * # threads : [71]\n", " * # threads : [2]\n" * 2])
def test_reference_pool_evidence(tmp_path: Path, measurements: list[models.AggregateResult], reported: str) -> None:
    """Reject missing, node-wide or duplicate thread reports even with correct affinity."""
    (tmp_path / "reference.log").write_text(reported)
    notes = models.RuntimeComparisonNotes(unsupported=[], failed=[])
    assert reports.build_runtime_comparisons(measurements, notes=notes) == {}
    assert "thread evidence" in notes.failed[0]


def test_reference_pool_request(measurements: list[models.AggregateResult]) -> None:
    """Reject a stale log that hides an absent or conflicting explicit thread limit."""
    trial = measurements[0].trials[0]
    for flags in ([], ["--threads", "71"], ["--threads", "2"] * 2):
        measurements[0].trials[0] = dataclasses.replace(trial, command_arguments=trial.command_arguments[:-2] + flags)
        assert reports.build_runtime_comparisons(measurements) == {}


def test_partial_trials(measurements: list[models.AggregateResult]) -> None:
    """A failed second repetition suppresses comparisons despite a surviving median."""
    for index, result in enumerate(measurements):
        second = dataclasses.replace(
            result.trials[0], name=f"{result.name}_trial01", status="failed" if index else "success"
        )
        measurements[index] = trials.aggregate_trial_results(
            name=result.name,
            implementation=result.implementation,
            trait_type=result.trait_type,
            device=result.device,
            warmup_count=0,
            trial_results=[result.trials[0], second],
        )
    assert measurements[1].status == "partial"
    assert measurements[1].median_wall_time_seconds == 1.0
    assert reports.build_runtime_comparisons(measurements) == {}


def test_firth_requires_score_and_matching_counts(tmp_path: Path, measurements: list[models.AggregateResult]) -> None:
    """Verify the candidate count independently against the output and reference."""
    for index, result in enumerate(measurements):
        name = result.name.replace("quantitative", "binary")
        arguments = result.trials[0].command_arguments.copy()
        arguments[arguments.index("--qt")] = "--bt"
        arguments.extend(
            ["--cc12", "--firth", "--approx"]
            if result.implementation == "regenie"
            else ["--binary-fallback", "firth_approximate"]
        )
        trial = dataclasses.replace(
            result.trials[0], name=f"{name}_trial00", trait_type="binary", command_arguments=arguments
        )
        if trial.device_diagnostics:
            trial.device_diagnostics["execution"].update(firth_components="cuda", firth_candidate_count=1)
        measurements[index] = dataclasses.replace(result, name=name, trait_type="binary", trials=[trial])
    notes = models.RuntimeComparisonNotes(unsupported=[], failed=[])
    assert reports.build_runtime_comparisons(measurements, notes=notes) == {}
    assert "score reference" in notes.failed[0]

    reference = measurements[0].trials[0]
    assert reference.output_path
    score_path = tmp_path / "score.regenie"
    pl.read_csv(reference.output_path, separator=" ").with_columns(LOG10P=pl.lit(2.0)).write_csv(
        score_path, separator=" "
    )
    (tmp_path / "score.log").write_text(" * # threads : [2]\n")
    score = dataclasses.replace(
        reference,
        name=f"{measurements[0].name}_score",
        command_arguments=[
            "regenie",
            "--bt",
            "--cc12",
            "--ref-first",
            "--threads",
            "2",
            "--out",
            str(tmp_path / "score"),
        ],
        output_path=str(score_path),
    )
    measurements[0] = dataclasses.replace(measurements[0], diagnostic_trials=[score])
    (tmp_path / "reference.log").write_text(
        " * # threads : [2]\nNumber of tests with Firth correction : 1\nNumber of failed tests : (0/1)\n"
    )
    trial = measurements[1].trials[0]
    assert trial.output_path and trial.device_diagnostics
    table = pl.read_parquet(trial.output_path)
    table.with_columns(CORRECTION_METHOD=pl.lit("firth_approximate")).write_parquet(trial.output_path)
    assert reports.build_runtime_comparisons(measurements, notes=notes), notes.failed
    add_warmups(measurements, tmp_path / "warmup")
    assert reports.build_runtime_comparisons(measurements, notes=notes), notes.failed
    warmup = measurements[1].warmup_trials[0]
    assert warmup.device_diagnostics
    warmup.device_diagnostics["execution"]["firth_candidate_count"] = 2
    assert reports.build_runtime_comparisons(measurements, notes=notes) == {}
    assert f"{warmup.name} Firth candidate count" in notes.failed[-1]
    warmup.device_diagnostics["execution"]["firth_candidate_count"] = 1

    measurements[1].trials[0] = dataclasses.replace(trial, command_arguments=["g", "regenie", "--bt"])
    assert reports.build_runtime_comparisons(measurements) == {}
    measurements[1].trials[0] = trial
    measurements[0].trials[0] = dataclasses.replace(reference, command_arguments=reference.command_arguments[:-1])
    assert reports.build_runtime_comparisons(measurements) == {}
    measurements[0].trials[0] = reference
    evidence = trial.device_diagnostics["execution"]
    evidence["firth_candidate_count"] = True
    assert not comparison.verified_device(trial)
    evidence["firth_candidate_count"] = 2
    assert reports.build_runtime_comparisons(measurements, notes=notes) == {}
    assert "candidate count" in notes.failed[-1]


def test_reference_score_is_recorded_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, measurements: list[models.AggregateResult]
) -> None:
    """Build real upstream commands while substituting only process execution."""

    def simulate_process(**options: typing.Any) -> models.TrialResult:
        arguments = options["command_arguments"]
        elapsed = 2.0 if "--firth" in arguments else 99.0
        return dataclasses.replace(
            measurements[0].trials[0],
            name=options["name"],
            command_arguments=arguments,
            trait_type="binary",
            wall_time_seconds=elapsed,
            process_wall_time_seconds=elapsed,
        )

    monkeypatch.setattr(execution, "run_logged_command", simulate_process)
    monkeypatch.setattr(execution, "process_cpu_affinity", lambda identifier: (4, 6))
    reference = trials.run_repeated_regenie_trials(
        name="headline_regenie_binary",
        trait_type="binary",
        regenie_executable="regenie",
        baseline_paths=types.SimpleNamespace(
            bgen_path=tmp_path / "inputs.bgen",
            sample_path=tmp_path / "inputs.sample",
            covariate_path=tmp_path / "covariates",
            binary_phenotype_path=tmp_path / "binary",
            regenie_prediction_list_path=tmp_path / "pred.list",
            baseline_directory=tmp_path,
        ),
        output_directory=tmp_path,
        log_directory=tmp_path,
        baseline_scope=models.RegenieBaselineScope(
            status=models.RegenieBaselineScopeStatus.FULL,
            variant_limit=None,
            extract_path=None,
            metadata_path=None,
            selected_variant_count=None,
            variant_identifiers=(),
            notes="",
        ),
        warmup_count=1,
        trial_count=1,
    )
    assert reference.median_wall_time_seconds == 2.0
    assert len(reference.diagnostic_trials) == 1
    score = reference.diagnostic_trials[0]
    assert "--bt" in score.command_arguments and "--firth" not in score.command_arguments
    assert "--firth" in reference.trials[0].command_arguments
    for trial in (*reference.trials, *reference.warmup_trials, score):
        assert trial.command_arguments[trial.command_arguments.index("--threads") + 1] == "2"
    manifest = artifacts.collect_summary_baseline_commands({"headline_results": [dataclasses.asdict(reference)]})
    assert [entry["name"] for entry in manifest] == [
        reference.warmup_trials[0].name,
        reference.trials[0].name,
        score.name,
    ]
