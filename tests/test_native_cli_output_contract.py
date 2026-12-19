"""Exercise public batch preflight, configured output roots and strict resume."""

from __future__ import annotations

import json
import subprocess
import sys
import typing

import tests.test_native_cli_interruptions as native_fixture

if typing.TYPE_CHECKING:
    from pathlib import Path


def invoke_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Isolate the native runner's process-global JAX and thread policies."""
    return subprocess.run(
        [sys.executable, "-c", "import g.cli\ng.cli.main()", *arguments],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_batch_checks_paths_before_execution_and_contents_per_entry(tmp_path: Path) -> None:
    """Keep a completed first run when the next sample file exists but is malformed."""
    native_fixture.write_native_inputs(tmp_path)
    first_config = tmp_path / "first.toml"
    second_config = tmp_path / "second.toml"
    first_root = tmp_path / "first.run"
    second_root = tmp_path / "second"
    missing_sample = tmp_path / "missing.sample"
    for config, sample, root in (
        (first_config, tmp_path / "input.sample", first_root),
        (second_config, missing_sample, second_root),
    ):
        config.write_text(
            f"""[input]
bgen = {json.dumps(str(tmp_path / "input.bgen"))}
sample = {json.dumps(str(sample))}
pheno_file = {json.dumps(str(tmp_path / "phenotypes.tsv"))}
pheno_columns = ["trait"]
covar_file = {json.dumps(str(tmp_path / "covariates.tsv"))}
covar_columns = ["age"]
pred = {json.dumps(str(tmp_path / "predictions.list"))}

[trait]
trait_type = "quantitative"
bsize = 1
[compute]
cpu_threads = 1
[diagnostics]
telemetry = "off"
[output]
writer_threads = 1
out = {json.dumps(str(tmp_path / "shared-prefix"))}
output_run_directory = {json.dumps(str(root))}
""",
            encoding="utf-8",
        )

    batch = ["batch", "--config", str(first_config), "--config", str(second_config)]
    missing = invoke_cli(*batch)
    assert missing.returncode == 1, missing
    assert "Batch config 2" in missing.stderr and "--sample path does not exist" in missing.stderr
    assert not first_root.exists()
    assert not second_root.exists()

    missing_sample.write_text("ID_1 ID_2\n", encoding="utf-8")
    malformed = invoke_cli(*batch)
    assert malformed.returncode == 1, malformed
    assert "must contain at least two header lines" in malformed.stderr, malformed
    first_run = first_root / "trait_0001_trait.regenie2_linear.run"
    manifest_path = first_run / "run_manifest.json"
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["status"] == "completed"
    assert not list(second_root.rglob("*.parquet"))

    # An explicit root still wins when a later CLI invocation changes --out.
    parts = first_run / "parts"
    original = {path.name: path.read_bytes() for path in parts.glob("*.parquet")}
    assert original
    with first_config.open("a", encoding="utf-8") as stream:
        stream.write("resume = true\n")
    resumed = invoke_cli("regenie", "--config", str(first_config), "--out", str(tmp_path / "override"))
    assert resumed.returncode == 0, resumed
    assert not (tmp_path / "override.g").exists()
    assert not (tmp_path / "shared-prefix.g").exists()
    assert original == {path.name: path.read_bytes() for path in parts.glob("*.parquet")}
