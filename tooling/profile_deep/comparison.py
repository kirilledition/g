"""Eligibility checks for paired Step 2 process timings."""

from __future__ import annotations

import math
import os
import statistics
import typing
from pathlib import Path

from tooling.benchmark import paper_parity

if typing.TYPE_CHECKING:
    from tooling.profile_deep import models as profile_deep_models


def verified_device(trial: profile_deep_models.TrialResult) -> bool:
    """Check work actually processed by the requested backend, including decoder fallbacks."""
    diagnostics = trial.device_diagnostics or {}
    execution = diagnostics.get("execution")
    if not isinstance(execution, dict) or trial.device not in {"cpu", "gpu"}:
        return False
    gpu = trial.device == "gpu"
    genotype_format = diagnostics.get("gpu_genotype_format")
    chunk_count = diagnostics.get("committed_chunk_count")
    firth_components = "not_applicable"
    if trial.trait_type == "binary":
        candidate_count = execution.get("firth_candidate_count")
        if not isinstance(candidate_count, int) or candidate_count <= 0:
            return False
        firth_components = "cuda" if gpu else "jax"
    return (
        diagnostics.get("resume") is False
        and diagnostics.get("telemetry") == "off"
        and diagnostics.get("configured_device") == trial.device
        and genotype_format in {"packed8", "dosage"}
        and diagnostics.get("association_backend") == f"jax_{genotype_format}"
        and execution.get("requested_device") == trial.device
        and execution.get("jax_platform") == ("cuda" if gpu else "cpu")
        and execution.get("genotype_format") == genotype_format
        and execution.get("decoder") == ("nvcomp" if gpu else "host")
        and execution.get("decoder_fallback_reason", "unknown") is None
        and execution.get("firth_components") == firth_components
        and execution.get("firth_fallback_reason", "unknown") is None
        and isinstance(chunk_count, int)
        and chunk_count > 0
        and execution.get("processed_chunk_count") == chunk_count
    )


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
    """Require equal resources, shared inputs and strict paper parity for every timed pair."""
    check_series(baseline)
    check_series(native)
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
            or "--bt" not in score.command_arguments
            or "--firth" in score.command_arguments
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
        if not trial.output_path or trial.output_path in outputs:
            raise ValueError(f"{trial.name} has missing or reused output")
        outputs.add(trial.output_path)
        if not trial.output_row_count or trial.output_row_count != reference.output_row_count:
            raise ValueError(f"{trial.name} has a different or empty output")
    for upstream, observed in zip(baseline.trials, native.trials, strict=True):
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
