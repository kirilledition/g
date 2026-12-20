"""Exercise three CPU analyses using the installed CLI and the existing synthetic demo."""

from __future__ import annotations

import argparse
import enum
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from tooling.common import execution
from tooling.workbench import demo

BLOCK_SIZE = 16


class Mode(enum.StrEnum):
    """Analyses exercised by the package installation check."""

    QUANTITATIVE = "qt"
    SCORE = "bt_score"
    FIRTH = "bt_firth"

    @property
    def phenotype(self) -> str:
        """Return the fixture column used in this analysis."""
        return "quantitative" if self is Mode.QUANTITATIVE else "binary"


def verify_output(root: Path, mode: Mode) -> int:
    """Check committed rows, part hashes and actual CPU work. Return the Firth candidate count."""
    (directory,) = root.glob("*.run")
    manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
    plan = manifest["execution_plan"]
    chunks = manifest["committed_chunks"]
    if (
        manifest["status"] != "completed"
        or manifest["runtime"]["device"] != "cpu"
        or plan["association_backend"]["kind"] != "jax_dosage"
        or plan["association_backend"]["genotype_format"] != "dosage"
        or plan["association_mode"] != ("regenie2_linear" if mode is Mode.QUANTITATIVE else "regenie2_binary")
        or plan["binary_correction_plan"]["method"] != ("firth_approximate" if mode is Mode.FIRTH else "score_only")
        or plan["phenotype_name"] != mode.phenotype
        or plan["sample_count"] != demo.SAMPLE_COUNT
        or plan["variant_count"] != demo.VARIANT_COUNT
    ):
        raise ValueError(f"{mode}: incomplete synthetic scan")
    starts = range(0, demo.VARIANT_COUNT, BLOCK_SIZE)
    for start, chunk in zip(starts, chunks, strict=True):
        stop = min(start + BLOCK_SIZE, demo.VARIANT_COUNT)
        if (
            chunk["chunk_identifier"] != start
            or chunk["variant_start_index"] != start
            or chunk["variant_stop_index"] != stop
            or chunk["row_count"] != stop - start
        ):
            raise ValueError(f"{mode}: inconsistent chunk coverage")
    parts = {
        part.name: hashlib.sha256(part.read_bytes()).hexdigest() for part in (directory / "parts").glob("*.parquet")
    }
    if parts != manifest["part_sha256"] or set(parts) != {chunk["chunk_file_name"] for chunk in chunks}:
        raise ValueError(f"{mode}: inconsistent Parquet output")

    with (root / "logs/events.jsonl").open(encoding="utf-8") as stream:
        (summary,) = (
            record for record in map(json.loads, stream) if record.get("event") == "association_execution_summary"
        )
    candidates = summary["firth_candidate_count"]
    if (
        summary["requested_device"] != "cpu"
        or summary["jax_platform"] != "cpu"
        or summary["genotype_format"] != "dosage"
        or summary["decoder_fallback_reason"] is not None
        or summary["firth_fallback_reason"] is not None
        or summary["decoder"] != "host"
        or not execution.verified_chunk_counts(summary, len(chunks), gpu=False, firth=mode is Mode.FIRTH)
        or summary["firth_components"] != ("jax" if mode is Mode.FIRTH else "not_applicable")
        or candidates > demo.VARIANT_COUNT
    ):
        raise ValueError(f"{mode}: unexpected CPU execution summary")
    return candidates


def run(directory: Path) -> None:
    """Run the console script from this interpreter's environment outside the checkout."""
    demo.create_demo_bundle(directory)
    (directory / "cpu.toml").write_text(
        "[compute]\ndevice = 'cpu'\ncpu_threads = 2\n"
        "[output]\nwriter_threads = 1\n[diagnostics]\ntelemetry = 'progress'\n",
        encoding="utf-8",
    )
    for mode in Mode:
        predictions = directory / f"{mode}.list"
        predictions.write_text(f"{mode.phenotype} synthetic.loco\n", encoding="utf-8")
        command = [
            str(Path(sys.executable).with_name("g")),
            "regenie",
            "--config",
            "cpu.toml",
            "--qt" if mode is Mode.QUANTITATIVE else "--bt",
            "--bgen",
            "synthetic.bgen",
            "--sample",
            "synthetic.sample",
            "--phenoFile",
            "phenotypes.tsv",
            "--phenoCol",
            mode.phenotype,
            "--covarFile",
            "covariates.tsv",
            "--covarCol",
            "age",
            "--pred",
            predictions.name,
            "--bsize",
            str(BLOCK_SIZE),
            "--out",
            str(mode),
        ]
        if mode is Mode.FIRTH:
            command.extend(["--binary-fallback", "firth_approximate", "--pThresh", "0.999999"])
        subprocess.run(
            command,
            cwd=directory,
            env={**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""},
            stdout=sys.stderr,
            check=True,
        )
        candidates = verify_output(directory / f"{mode}.g", mode)
        print(f"{mode} CPU rows={demo.VARIANT_COUNT} firth_candidates={candidates}")


def main() -> None:
    """Use a fresh working directory for each installation check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)


if __name__ == "__main__":
    main()
