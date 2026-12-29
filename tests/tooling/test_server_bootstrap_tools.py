"""Exercise the server's repository-local Rust toolchain selection."""

from __future__ import annotations

import subprocess
import typing
from unittest import mock

import pytest

from tooling.server import bootstrap_tools

if typing.TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("probe_status", [0, 1])
def test_local_toolchain_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe_status: int) -> None:
    """Reuse a matching local Rust and repair missing toolchains without touching user state."""
    cargo_home = tmp_path / "rust" / "cargo"
    binary_directory = cargo_home / "bin"
    binary_directory.mkdir(parents=True)
    for command in ("cargo", "rustc", "rustup"):
        (binary_directory / command).touch()
    monkeypatch.setenv("RUSTUP_TOOLCHAIN", "nightly")
    version = bootstrap_tools.RUST_TOOLCHAIN_VERSION
    probe_result = subprocess.CompletedProcess(
        args=["rustc", "--version"], returncode=probe_status, stdout=f"rustc {version} (test)"
    )
    with mock.patch.object(subprocess, "run", return_value=probe_result) as run_command:
        bootstrap_tools.install_rust_toolchain(tmp_path, tmp_path / "downloads")
    calls = run_command.call_args_list
    assert calls[0].args[0] == [str(binary_directory / "rustc"), "--version"]
    for call in calls:
        environment = call.kwargs["env"]
        assert environment["CARGO_HOME"] == str(cargo_home)
        assert environment["RUSTUP_HOME"] == str(tmp_path / "rust" / "rustup")
        assert "RUSTUP_TOOLCHAIN" not in environment
    if probe_status == 0:
        assert len(calls) == 1
    else:
        assert calls[1].args[0][1:] == ["toolchain", "install", version, "--profile", "minimal"]
        assert calls[2].args[0][1:] == ["default", version]
