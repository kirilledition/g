# Development

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | main branch as of 2026-06-30 development workflow index | Development maintainers |

Use `uv` for dependency management and `just` for project commands. Run
`just help` before choosing a task-specific recipe.

## Local CPU setup on NixOS

From a fresh checkout on x86-64 Linux, use the flake's Python 3.15 and Rust
toolchain. The first build needs access to the pinned dependencies. The Python
environment includes CUDA libraries even for CPU runs. The smoke test creates
its own inputs and needs neither a GPU nor a dataset download.

When upgrading an existing checkout, leave the old virtual environment and
development shell before entering the updated flake. Run the frozen sync to
rebuild the native module for the new JAX and nvCOMP interfaces. Keep any
local additions to the old virtual environment in a separate backup. The
project targets Python 3.15 for development and still supports 3.14 through
the stable Python ABI. Rust 1.101.0 is the minimum for the workspace.

```bash
nix develop --no-update-lock-file
export UV_FROZEN=1 UV_PYTHON_DOWNLOADS=never
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
export CARGO_BUILD_JOBS=4 GWAS_ENGINE_PYTEST_WORKERS=1
uv sync --frozen --group dev
uv run --no-sync python -c 'import g._core, jax; print(g._core.__file__, jax.__version__, jax.devices()); assert jax.config.x64_enabled and jax.default_backend() == "cpu"'
uv run --no-sync g --help
uv run --no-sync g regenie --help
uv run --no-sync pytest -q tests/test_qt_precision.py::test_native_qt_precision_and_resume
```

The test checks numerical precision, Parquet output and recovery from an
interrupted run. The shell keeps Nix tools first when a recipe loads the
server environment. It also provides the C++ runtime for Python wheels and
the system headers for the pinned Clang-Tidy. Some prebuilt development
tools expect the standard Linux ELF loader. The tested NixOS host provides
it through `nix-ld`.

The shell provides REGENIE 4.1.3 as `regenie`. Use `regenie-4.1` when
reproducing the commands in `tests/parity/golden_metadata.json`. Keep
the original qualification metadata with its original reference version.

Run the CPU checks in the same shell. The checks and documentation build
switch dependency groups, so restore the development environment afterwards.

```bash
just check
uv sync --frozen --group dev
just rust-test
just test
just docs-build
uv sync --frozen --group dev
```

## Context7 documentation lookup

The development shell provides `ctx7` from the pinned Nixpkgs input. Run the
following commands from the project root. Inside `nix develop`, omit
`nix develop --command`.

```bash
nix develop --command ctx7 --version
nix develop --command ctx7 library Context7 "How do I query documentation?"
nix develop --command ctx7 docs /upstash/context7 "How do I query documentation?"
```

In a trusted checkout, the project instructions select the local `find-docs`
skill. Codex can still list a user-level `context7-mcp` skill and its MCP
server. The project leaves both user settings unchanged. Documentation
queries require network access. Keep credentials and private data out of
the repository and the query text.

## Local GPU check on NixOS

Use the same flake and locked packages as the CPU setup. In a fresh shell on
a workstation with a compatible NVIDIA driver, run

```bash
nix develop --no-update-lock-file
export UV_FROZEN=1 UV_PYTHON_DOWNLOADS=never CARGO_BUILD_JOBS=4
uv sync --frozen --group dev
nvidia-smi
just doctor-jax
just test-gpu-local
```

The recipe selects CUDA only for this process. It checks GPU placement,
precision, resume, compressed genotypes and approximate Firth using generated
inputs. It disables JAX memory preallocation so the desktop can share the card.
For real scans, select the device in the
[TOML configuration](../public/gpu-and-clusters.md).

## Other development environments

```bash
just dev-bootstrap
just doctor
```

For GPU-capable development:

```bash
just dev-bootstrap-gpu
just doctor-jax
```

Server-specific CPU/GPU routing, SLURM nodes, caches, and environment variables
belong in [Server Gauss SLURM](server-gauss-slurm.md). Reduced-toolchain local
setup belongs in [No-Nix Development](no-nix-development.md).

## Common Checks

On the gauss login node, use `just test-local-focused` with a prepared
environment. Run `just check-local` on a workstation or compute node.

Repository-wide checks:

```bash
just format
just lint
just typecheck
```

CI checks the README code-size summary but does not push refresh commits to
protected `main`. After changing tracked files under `crates/`, `src/`, or
`README.md`, run `scripts/update_readme_code_summary.py` with `cloc` 2.12 and
commit the updated README in the same branch. The immutable source commit and
checksum in `.github/workflows/readme-code-size.yml` are the canonical tool pin;
pass a downloaded copy with `--cloc-command "perl /path/to/cloc"` when the
system `cloc` is a different version.

Full CPU validation, GPU validation, large test suites, and native builds should
run through the appropriate local or SLURM workflow for the current host. See
[Testing and Parity](testing-and-parity.md) and [Server Gauss SLURM](server-gauss-slurm.md).

## Documentation

Serve and build the Zensical site:

```bash
just docs-serve
just docs-build
just docs-check
```

When changing user-facing CLI behavior, configuration, input/output contracts,
runtime behavior, performance assumptions, or deployment workflow, update the
relevant page under `documentation/public/` in the same branch. When changing
development workflows or docs infrastructure, update the relevant page under
`documentation/development/`.

Generated `documentation_rendered_website/` output is local build output and is
not committed.

See [Documentation Operations](documentation.md) for publishing setup, theme
configuration, GitHub Pages settings, and documentation workflow behavior.

## Development Contracts

| Topic | Page |
| --- | --- |
| Code style and review rules | [Style Guide](style-guide.md) |
| Architecture map | [Architecture](architecture.md) |
| Architecture cleanup and Rust migration | [Architecture Cleanup](architecture-cleanup.md) |
| CLI/TOML configuration frontend | [Configuration Frontend](configuration-frontend.md) |
| Native BGEN, sample, output, and manifest boundaries | [Native I/O](native-io.md) |
| Native integer boundary policy | [Integer Policy](integer-policy.md) |
| Native integer type audit | [Integer Type Audit](integer-type-audit.md) |
| JAX quantitative, binary, and Firth kernels | [Compute Kernels](compute-kernels.md) |
| Testing, correctness, and parity expectations | [Testing and Parity](testing-and-parity.md) |
| Pre-release REGENIE Step 2 parity gate | [REGENIE Parity Suite](regenie-parity-suite.md) |
| Benchmark taxonomy and protocols | [Benchmarking](benchmarking.md) |
| Warm GPU measurements and optimization plan | [GPU performance plan](gpu-performance-plan-2026-12-21.md) and [results](performance-review-2026-12-21.md) |
| Stack choices, prepared input reuse and numerical limits | [GPU architecture review](gpu-architecture-review-2026-12-23.md) |
| Telemetry and logging architecture | [Telemetry](telemetry.md) |
| Development tooling | [Tooling](tooling.md) |
| Justfile recipes | [Justfile Command Reference](justfile.md) |
| Roadmap | [Roadmap](roadmap.md) |

Internal scratchpad notes are direct-path development material and may be stale.
