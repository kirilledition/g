# No-Nix Development

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | main branch as of 2026-06-30 reduced local toolchain workflow | Development maintainers |

Some development environments for this repo have `uv` and `maturin` available
but do not expose `nix`, `cargo`, `rustfmt`, or `cargo-clippy` directly.
Linux native builds also require a `cc` compiler driver plus `mold` and
`ld.mold` on `PATH`; the repo Cargo configuration uses them by default.

With `just` and Cargo available, use the following commands on a workstation
or compute node. `check-local` calls `cargo metadata` to check workspace
boundaries.

```bash
just check-local
just test-local
```

For a prepared environment without Cargo, run the Python checks directly.
Use `--no-sync` to avoid rebuilding the extension.

```bash
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
uv run --no-sync ty check src tests scripts tooling deploy/workbench
uv run --no-sync pytest tests/test_regenie2_linear.py tests/test_regenie2_binary.py
uv run --no-sync pytest tests/ -m "not phase0_data and not phase1_parity"
```

These tests use the installed native extension. When a Rust toolchain is
available, verify that the extension still builds with the following command.

```bash
uv run maturin develop
```

Keep this lane local and focused. On the gauss login node, do not use the
reduced-toolchain lane as a substitute for full validation. Full Python suites,
Rust builds, Rust test builds, and mixed Python/Rust validation should use the
CPU SLURM lane:

```bash
just slurm-cpu-check
just slurm-cpu-test
just slurm-cpu-rust-build
just slurm-cpu-rust-test
```

The CPU SLURM recipes derive Cargo and pytest worker counts from the allocation.
Outside SLURM, Cargo defaults to 30 build jobs. Local `test-local` remains
serial by default so focused failures are easy to read and do not queue a SLURM
job.

Full Rust formatting and clippy checks still require an environment with the
Rust toolchain available:

```bash
cargo fmt
cargo clippy --workspace --all-targets -- -W clippy::pedantic
```

Cargo 1.97 or newer reads the repository's `build.warnings = "deny"` policy,
so local workspace warnings are errors without repeating `-D warnings` on each
command.

Rust coverage also requires `cargo-llvm-cov`:

```bash
cargo install --locked --version 0.9.4 cargo-llvm-cov
cargo llvm-cov --workspace --all-targets --ignore-filename-regex '(^|/)(benches|tests)/' --fail-under-lines 90
```
