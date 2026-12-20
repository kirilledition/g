# No-Nix Development

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | main branch as of 2026-06-30 reduced local toolchain workflow | Development maintainers |

Some development environments for this repo have `uv` and `maturin` available
but do not expose `nix`, `cargo`, `rustfmt`, or `cargo-clippy` directly.
Linux native builds also require a `cc` compiler driver plus `mold` and
`ld.mold` on `PATH`; the repo Cargo configuration uses them by default.

If `just` is installed, use the local no-Nix lane for day-to-day iteration:

```bash
just check-local
just test-local
```

Equivalent commands without `just`:

```bash
uv run ruff format --check .
uv run ruff check .
uv run ty check src tests scripts tooling
uv run pytest tests/test_regenie2_linear.py tests/test_regenie2_binary.py
uv run pytest tests/ -m "not phase0_data and not phase1_parity"
```

The pytest commands are the normal local smoke for the installed native
extension. When a Rust toolchain is available to maturin, they also exercise
extension rebuilds through the `uv` cache keys. For an explicit
native-extension compile smoke in that environment, run:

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

## Package checks

The `package-install` CI job builds the wheel from the source archive. The
root `Cargo.toml` lists files for that archive, and Maturin packages dependent
workspace crates separately. Keep native build inputs, Python type stubs,
the citation file and vendored notices in the archive. Local build flags in
`.cargo/config.toml`, reference software, run data and results stay outside it.

Run the same check from the checkout on an allocated Linux x86-64 CPU node.
Use a new path outside the checkout. The script needs Bash, GNU coreutils,
tar, the usual build tools and a filesystem supporting hard links.

```bash
package_directory=$(mktemp -d)
bash tooling/release/check_install.sh "$package_directory/check"
(cd "$package_directory/check/artifacts" && sha256sum --check SHA256SUMS)
```

The script exports build constraints and hashed runtime requirements from the frozen lockfile,
builds a wheel from the sdist, then runs the checkout’s
[wheel preparation utility](justfile.md#prepare-an-unsigned-wheel). It uses
the commit timestamp by default, remaps local Cargo registry paths in
Rust diagnostics and strips debug information and symbols from the packaged
extension. The installed extension is checked for the absolute build, home
and Cargo home directories. These steps do not guarantee identical binaries across
toolchains or compatibility with other Linux distributions.

The root `build.rs` copies five original documents into Cargo's output directory.
Maturin includes them under `g/provenance/` in a wheel. During an editable
installation such as `uv sync`, Maturin also writes generated copies under
`src/g/provenance/`. Git ignores this directory. Edit the original files
listed below and rebuild the package to refresh the copies.

The package check compares the checkout with the sdist, raw
wheel, prepared wheel and fresh installation. It also verifies both wheel
inventories and the documented SHA-256 digests of three OpenXLA headers,
the OpenXLA license and both pairs of CUDA source and PTX files.
`artifacts/materials.txt` lists the installed documents and their SHA-256
values relative to `site-packages`.

Keep the five documents below non-executable. The package check rejects
execute bits in the POSIX checkout and installation, the sdist and Unix
wheel entries. Read and write permissions can vary with the build process's
umask. A direct build can preserve an execute bit that the sdist drops,
changing the wheel checksum even when the document bytes match.

| Installed name under `g/provenance/` | Source in the checkout and sdist |
| --- | --- |
| `CITATION.cff` | `CITATION.cff` |
| `OpenXLA-LICENSE.txt` | `vendor/openxla/LICENSE` |
| `OpenXLA-README.md` | `vendor/openxla/README-provenance.md` |
| `firth-components.md` | `crates/compute-cuda/native/README-kernel-provenance.md` |
| `packed8.md` | `crates/genotype-cuda/native/README-kernel-provenance.md` |

The license text covers the vendored OpenXLA files. Check the project's
own licensing and the terms for each dependency before distribution.

The prepared wheel is installed into a fresh Python 3.14 environment. Outside
the checkout, the check verifies the installed stub, metadata version, CLI
help and three CPU scans on the existing synthetic demo. Its 128 samples
and 32 variants use zero LOCO predictions. The Firth scan uses the demo’s
high candidate threshold to exercise correction. The check requires completed
manifests, matching Parquet checksums and CPU execution counters. Run the
[public comparison](../public/quickstart.md#public-example) separately
before using a release for scientific results.

After successful checks, CI retains the sdist, prepared wheel, checksums and short text reports from
`artifacts/`. Keep the raw wheel in `raw/` and local build logs private.

## Coverage

Rust coverage also requires `cargo-llvm-cov`:

```bash
cargo install --locked --version 0.8.7 cargo-llvm-cov
cargo llvm-cov --workspace --all-targets --ignore-filename-regex '(^|/)(benches|tests)/' --fail-under-lines 90
```
