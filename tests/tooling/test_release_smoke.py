"""Check release smoke evidence without importing the installed engine or starting JAX."""

from __future__ import annotations

import hashlib
import json
import typing

import pytest

from tooling.release import smoke
from tooling.workbench import demo

if typing.TYPE_CHECKING:
    from pathlib import Path


def synthetic_run(root: Path, mode: smoke.Mode, *, candidates: int | None = None) -> None:
    """Write the minimal completed manifest and telemetry consumed by the package check."""
    directory = root / "trait.run"
    parts = directory / "parts"
    parts.mkdir(parents=True)
    (parts / "first.parquet").write_bytes(b"part")
    manifest = {
        "status": "completed",
        "runtime": {"device": "cpu"},
        "execution_plan": {
            "association_backend": {"kind": "jax_dosage", "genotype_format": "dosage"},
            "association_mode": "regenie2_linear" if mode is smoke.Mode.QUANTITATIVE else "regenie2_binary",
            "binary_correction_plan": {"method": "firth_approximate" if mode is smoke.Mode.FIRTH else "score_only"},
            "phenotype_name": mode.phenotype,
            "sample_count": demo.SAMPLE_COUNT,
            "variant_count": demo.VARIANT_COUNT,
        },
        "committed_chunks": [
            {
                "chunk_file_name": "first.parquet",
                "chunk_identifier": start,
                "variant_start_index": start,
                "variant_stop_index": start + 16,
                "row_count": 16,
            }
            for start in (0, 16)
        ],
        "part_sha256": {"first.parquet": hashlib.sha256(b"part").hexdigest()},
    }
    (directory / "run_manifest.json").write_text(json.dumps(manifest))
    summary = {
        "event": "association_execution_summary",
        "jax_platform": "cpu",
        "requested_device": "cpu",
        "genotype_format": "dosage",
        "decoder_fallback_reason": None,
        "firth_fallback_reason": None,
        "decoder": "host",
        "host_decode_count": 2,
        "nvcomp_decode_count": 0,
        "shared_source_decode_count": 0,
        "processed_chunk_count": 2,
        "firth_candidate_count": int(mode is smoke.Mode.FIRTH) if candidates is None else candidates,
        "firth_components": "jax" if mode is smoke.Mode.FIRTH else "not_applicable",
    }
    (root / "logs").mkdir()
    (root / "logs/events.jsonl").write_text('{"g_event":"diagnostic"}\n' + json.dumps(summary) + "\n")


@pytest.mark.parametrize("mode", list(smoke.Mode))
def test_complete_scan(tmp_path: Path, mode: smoke.Mode) -> None:
    """Accept the three installed execution modes."""
    synthetic_run(tmp_path, mode)
    assert smoke.verify_output(tmp_path, mode) == int(mode is smoke.Mode.FIRTH)


def test_changed_part(tmp_path: Path) -> None:
    """An intact manifest cannot certify a corrupted part."""
    synthetic_run(tmp_path, smoke.Mode.QUANTITATIVE)
    (tmp_path / "trait.run/parts/first.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Parquet output"):
        smoke.verify_output(tmp_path, smoke.Mode.QUANTITATIVE)


@pytest.mark.parametrize("candidates", [0, True, demo.VARIANT_COUNT + 1])
def test_missing_firth_work(tmp_path: Path, candidates: int) -> None:
    """A selected implementation alone cannot establish a Firth correction."""
    synthetic_run(tmp_path, smoke.Mode.FIRTH, candidates=candidates)
    with pytest.raises(ValueError, match="execution summary"):
        smoke.verify_output(tmp_path, smoke.Mode.FIRTH)


@pytest.mark.parametrize(
    "override",
    [
        {"association_mode": "regenie2_linear"},
        {"binary_correction_plan": {"method": "firth_approximate"}},
        {"association_backend": {"kind": "jax_packed8", "genotype_format": "packed8"}},
    ],
)
def test_wrong_score_plan(tmp_path: Path, override: dict[str, object]) -> None:
    """Reject the right phenotype run under a different model or backend."""
    synthetic_run(tmp_path, smoke.Mode.SCORE)
    path = tmp_path / "trait.run/run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["execution_plan"].update(override)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incomplete synthetic scan"):
        smoke.verify_output(tmp_path, smoke.Mode.SCORE)


@pytest.mark.parametrize("field", ["decoder_fallback_reason", "firth_fallback_reason"])
def test_unexpected_fallback(tmp_path: Path, field: str) -> None:
    """The direct CPU smoke control must not record a fallback."""
    synthetic_run(tmp_path, smoke.Mode.FIRTH)
    events = tmp_path / "logs/events.jsonl"
    records = [json.loads(line) for line in events.read_text().splitlines()]
    records[-1][field] = "unexpected"
    events.write_text("\n".join(map(json.dumps, records)) + "\n")
    with pytest.raises(ValueError, match="execution summary"):
        smoke.verify_output(tmp_path, smoke.Mode.FIRTH)


@pytest.mark.parametrize("field", ["chunk_identifier", "variant_start_index", "variant_stop_index", "row_count"])
def test_invalid_chunk_range(tmp_path: Path, field: str) -> None:
    """Two valid chunks can share a file, but each range must cover its own block."""
    synthetic_run(tmp_path, smoke.Mode.QUANTITATIVE)
    path = tmp_path / "trait.run/run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["committed_chunks"][1][field] = 0
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="chunk coverage"):
        smoke.verify_output(tmp_path, smoke.Mode.QUANTITATIVE)
