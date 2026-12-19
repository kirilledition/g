"""Check the PR selector and native build inputs used for public comparisons."""

import subprocess
import tomllib
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[2]
NATIVE_INPUTS = (
    "src/binding/cli.rs",
    "native/cuda-build/artifact_verification.rs",
    "native/cuda-driver/cuda_driver.h",
    "vendor/openxla/xla/ffi/api/ffi.h",
    "crates/compute-cuda/native/firth_components_kernel.compute_70.ptx",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".cargo/config.toml",
)


@pytest.mark.parametrize("changed_file", [*NATIVE_INPUTS, "tooling/common/g_regenie.py", "README.md"])
def test_paper_open_selects_engine_and_comparison_changes(tmp_path: Path, changed_file: str) -> None:
    """Exercise the workflow's Git pathspec on an isolated index without creating commits."""
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    source = tmp_path / changed_file
    source.parent.mkdir(parents=True, exist_ok=True)
    source.touch()
    subprocess.run(["git", "add", "--force", "--", changed_file], cwd=tmp_path, check=True)
    result = subprocess.run(
        ["bash", REPOSITORY / ".github/paper-open-changes.sh", "--cached"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == ("" if changed_file == "README.md" else "run=true\n")


def test_native_inputs_invalidate_project_cache() -> None:
    """Keep the shared native build verifier and its inputs in the uv cache keys."""
    with (REPOSITORY / "pyproject.toml").open("rb") as project:
        keys = tomllib.load(project)["tool"]["uv"]["cache-keys"]
    patterns = [key["file"] for key in keys if "file" in key]
    for source in NATIVE_INPUTS:
        assert any(Path(source).full_match(pattern) for pattern in patterns), source
