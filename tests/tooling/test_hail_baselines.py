"""Check the optional Hail workflow without importing Spark or starting a JVM."""

from __future__ import annotations

import typing

from tooling import configuration
from tooling.benchmark import benchmark

if typing.TYPE_CHECKING:
    from pathlib import Path


def test_hail_commands_pass_one_covariate_string_to_hydra(tmp_path: Path) -> None:
    """Keep the comma-separated column names out of Hydra's sweep syntax."""
    paths = benchmark.build_baseline_paths(tmp_path)
    commands = {
        "benchmark_hail_baseline": benchmark.build_hail_cache_prepare_command("python", paths, cache_mode="refresh"),
        "benchmark_hail_suite": benchmark.build_hail_suite_command("python", paths, cache_mode="require"),
    }
    for config_name, command in commands.items():
        config = configuration.compose_config(config_name=config_name, overrides=command[3:])
        assert config.tool.covar_names == "age,sex"
