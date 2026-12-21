import shlex
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (ROOT / "deploy/workbench/Dockerfile").read_text(encoding="utf-8")
BUILDER = DOCKERFILE.split("FROM dependencies AS native-build", 1)[1].split("maturin build", 1)[0]


def test_provenance_inputs_reach_the_native_build_and_trigger_image_checks() -> None:
    dependencies = DOCKERFILE.split(" AS dependencies", 1)[1].split("uv sync", 1)[0]
    dependency_copies = [shlex.split(line) for line in dependencies.splitlines() if line.startswith("COPY ")]
    assert any("PACKAGE.md" in command[1:-1] and command[-1] == "./" for command in dependency_copies)
    copies = [shlex.split(line) for line in BUILDER.splitlines() if line.startswith("COPY ")]
    root_inputs = {source for command in copies if command[-1] == "./" for source in command[1:-1]}
    assert {"build.rs", "CITATION.cff"} <= root_inputs
    for directory in ("crates", "vendor/openxla"):
        assert ["COPY", directory, f"./{directory}"] in copies

    patterns = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    workflow = (ROOT / ".github/workflows/workbench-image.yml").read_text(encoding="utf-8")
    triggers = workflow.split("    paths:\n", 1)[1].split("  workflow_dispatch:", 1)[0].splitlines()
    for pattern in ("build.rs", "CITATION.cff", "PACKAGE.md", "crates/**", "vendor/openxla/**"):
        assert f"!{pattern}" in patterns[patterns.index("**") + 1 :]
        assert f"      - {pattern}" in triggers


def test_workbench_uses_the_locked_project_build_backend() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    build_group = project["dependency-groups"]["workbench-build"]
    assert build_group == project["build-system"]["requires"]
    assert project["build-system"]["build-backend"] == "maturin"
    assert "maturin build --release --locked" in DOCKERFILE
    assert any("uv sync --locked" in line and "--group workbench-build" in line for line in BUILDER.splitlines())
