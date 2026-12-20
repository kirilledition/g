"""Eligibility checks for paired Step 2 process timings."""

from __future__ import annotations

import itertools
import math
import os
import re
import statistics
import typing
from pathlib import Path

from tooling.benchmark import paper_parity
from tooling.common import execution as execution_evidence

if typing.TYPE_CHECKING:
    from tooling.profile_deep import models as profile_deep_models


def verified_device(trial: profile_deep_models.TrialResult) -> bool:
    """Check work actually processed by the requested backend, including decoder fallbacks."""
    diagnostics = trial.device_diagnostics or {}
    execution = diagnostics.get("execution")
    if not isinstance(execution, dict) or trial.device not in {"cpu", "gpu"}:
        return False
    gpu = trial.device == "gpu"
    genotype_format = "packed8" if gpu else "dosage"
    firth = trial.trait_type == "binary"
    firth_components = "not_applicable"
    if firth:
        firth_components = "cuda" if gpu else "jax"
    elif trial.trait_type != "quantitative":
        return False
    return (
        diagnostics.get("resume") is False
        and diagnostics.get("telemetry") == "off"
        and diagnostics.get("configured_device") == trial.device
        and diagnostics.get("gpu_genotype_format") == genotype_format
        and diagnostics.get("association_backend") == f"jax_{genotype_format}"
        and execution.get("requested_device") == trial.device
        and execution.get("jax_platform") == ("cuda" if gpu else "cpu")
        and execution.get("genotype_format") == genotype_format
        and execution.get("decoder") == ("nvcomp" if gpu else "host")
        and execution.get("decoder_fallback_reason", "unknown") is None
        and execution.get("firth_components") == firth_components
        and execution.get("firth_fallback_reason", "unknown") is None
        and execution_evidence.verified_chunk_counts(
            execution, diagnostics.get("committed_chunk_count"), gpu=gpu, firth=firth
        )
    )


def matches_profile_mode(trial: profile_deep_models.TrialResult, *, score_only: bool) -> bool:
    """Check the mode switches emitted by the two single-phenotype command builders."""
    arguments = trial.command_arguments
    if trial.implementation == "regenie" and arguments.count("--ref-first") != 1:
        return False
    if trial.trait_type == "quantitative":
        return (
            not score_only
            and arguments.count("--qt") == 1
            and not any(flag in arguments for flag in ("--bt", "--cc12", "--firth", "--approx", "--binary-fallback"))
        )
    if trial.trait_type != "binary" or arguments.count("--bt") != 1 or "--qt" in arguments:
        return False
    if trial.implementation == "regenie":
        expected = 0 if score_only else 1
        return arguments.count("--cc12") == 1 and arguments.count("--firth") == arguments.count("--approx") == expected
    if score_only or arguments.count("--binary-fallback") != 1:
        return False
    index = arguments.index("--binary-fallback") + 1
    return index < len(arguments) and arguments[index] == "firth_approximate"


def check_reference_threads(trial: profile_deep_models.TrialResult) -> None:
    """Check both requested and reported REGENIE threads against the inherited CPU set."""
    arguments = trial.command_arguments
    expected = str(len(trial.cpu_affinity))
    if arguments.count("--threads") != 1 or arguments[arguments.index("--threads") + 1] != expected:
        raise ValueError(f"{trial.name} lacks a REGENIE thread limit matching CPU affinity")
    prefix = arguments[arguments.index("--out") + 1]
    with Path(f"{prefix}.log").open(encoding="utf-8") as stream:
        counts = [match[1] for line in stream if (match := re.fullmatch(r"\s*\*\s*# threads\s*:\s*\[(\d+)\]\s*", line))]
    if counts != [expected]:
        raise ValueError(f"{trial.name} has missing or inconsistent REGENIE thread evidence")


def check_series(result: profile_deep_models.AggregateResult) -> None:
    """Reject missing repetitions, mixed warmups, diagnostic commands and stale medians."""
    if (
        result.status != "success"
        or result.trial_count <= 0
        or result.trial_count != len(result.trials)
        or result.warmup_count != len(result.warmup_trials)
    ):
        raise ValueError(f"{result.name} is incomplete ({result.status})")
    times: list[float] = []
    for role, trials in (("warmup", result.warmup_trials), ("trial", result.trials)):
        for index, trial in enumerate(trials):
            elapsed = trial.process_wall_time_seconds
            if (
                trial.name != f"{result.name}_{role}{index:02d}"
                or trial.status != "success"
                or trial.implementation != result.implementation
                or trial.trait_type != result.trait_type
                or trial.device != result.device
                or elapsed is None
                or not math.isfinite(elapsed)
                or elapsed <= 0
                or elapsed != trial.wall_time_seconds
                or trial.stage_timing_path
                or trial.profile_summary_path
                or trial.profiler_artifact_path
                or trial.regenie_profile_path
                or "--extract" in trial.command_arguments
                or not matches_profile_mode(trial, score_only=False)
            ):
                raise ValueError(f"{trial.name} is not a complete, uninstrumented {role} on the full input")
            if trial.implementation == "g" and not verified_device(trial):
                raise ValueError(f"{trial.name} lacks matching execution evidence or resumed work")
            if role == "trial":
                times.append(elapsed)
    if statistics.median(times) != result.median_wall_time_seconds:
        raise ValueError(f"{result.name} median differs from measured CLI times")


def check_equivalent_work(
    baseline: profile_deep_models.AggregateResult,
    native: profile_deep_models.AggregateResult,
    checks: dict[str, dict[str, object]],
) -> None:
    """Require equal resources, shared inputs and strict parity for every warmup and measured pair."""
    for trial in (*native.warmup_trials, *native.trials):
        checks.pop(trial.name, None)
    check_series(baseline)
    check_series(native)
    if baseline.trait_type != native.trait_type:
        raise ValueError("The two timing series describe different traits")
    if baseline.trial_count != native.trial_count or baseline.warmup_count != native.warmup_count:
        raise ValueError("Different numbers of measured trials or warmups")
    reference = baseline.trials[0]
    affinity = reference.cpu_affinity
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if not affinity or (len(affinity) > int(allocated) if allocated else len(affinity) >= (os.cpu_count() or 0)):
        raise ValueError("No verified external CPU limit, use a bound Slurm step or taskset")
    score_path = None
    if native.trait_type == "binary":
        if len(baseline.diagnostic_trials) != 1:
            raise ValueError("Missing separate REGENIE score reference")
        score = baseline.diagnostic_trials[0]
        if (
            score.name != f"{baseline.name}_score"
            or score.status != "success"
            or score.output_path is None
            or score.implementation != baseline.implementation
            or not matches_profile_mode(score, score_only=True)
            or "--extract" in score.command_arguments
        ):
            raise ValueError("Invalid REGENIE score reference")
        score_path = Path(score.output_path)
    outputs: set[str] = set()
    for trial in [
        *baseline.warmup_trials,
        *baseline.trials,
        *baseline.diagnostic_trials,
        *native.warmup_trials,
        *native.trials,
    ]:
        if not trial.input_sha256 or trial.input_sha256 != reference.input_sha256:
            raise ValueError(f"{trial.name} has missing or changed inputs, including LOCO")
        if trial.cpu_affinity != affinity:
            raise ValueError(f"{trial.name} has a different CPU affinity")
        if trial.implementation == "regenie":
            check_reference_threads(trial)
        if not trial.output_path or trial.output_path in outputs:
            raise ValueError(f"{trial.name} has missing or reused output")
        outputs.add(trial.output_path)
        if not trial.output_row_count or trial.output_row_count != reference.output_row_count:
            raise ValueError(f"{trial.name} has a different or empty output")
    warmup_pairs = zip(baseline.warmup_trials, native.warmup_trials, strict=True)
    measured_pairs = zip(baseline.trials, native.trials, strict=True)
    for upstream, observed in itertools.chain(warmup_pairs, measured_pairs):
        if upstream.output_path is None or observed.application_output_run_directory is None:
            raise ValueError(f"{observed.name} lacks outputs for parity checks")
        prefix = upstream.command_arguments[upstream.command_arguments.index("--out") + 1]
        report = paper_parity.compare_outputs(
            mode="bt_firth" if native.trait_type == "binary" else "qt",
            upstream_table=Path(upstream.output_path),
            upstream_log=Path(f"{prefix}.log"),
            native_output_root=Path(observed.application_output_run_directory).parent,
            upstream_score_table=score_path,
            strict=True,
        )
        checks[observed.name] = report
        if report.get("status") != "passed":
            raise ValueError(f"{observed.name} failed strict output parity")
        if native.trait_type == "binary":
            corrections = report.get("corrections")
            counts = corrections.get("native") if isinstance(corrections, dict) else None
            execution = (observed.device_diagnostics or {}).get("execution")
            if (
                not isinstance(counts, dict)
                or not isinstance(execution, dict)
                or counts.get("correction_count") != execution.get("firth_candidate_count")
            ):
                raise ValueError(f"{observed.name} Firth candidate count differs from output corrections")
