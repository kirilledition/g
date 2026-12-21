# Installation

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | Linux checkout and local distribution installs | Public user docs |

`g` is pre-release. The primary installation path uses a Git checkout with
a repository-local `uv` environment. If you have a wheel or source distribution
from a specific build, follow [Install a Local Build](#install-a-local-build).

Use this page when you want to run your own GWAS. If you want to change the code, skip to
[Development Installation](#development-installation).

## External Tools

Install or load these tools before syncing the Python environment:

| Tool | Needed for | Install page |
| --- | --- | --- |
| `git` | Clone the repository | [Git install guide](https://git-scm.com/book/en/v2/Getting-Started-Installing-Git) |
| `uv` | Create the isolated Python environment and install Python `3.14` | [uv installation](https://docs.astral.sh/uv/getting-started/installation/) |
| Rust 1.97.1/Cargo | Build the native extension from source | [rustup installation](https://rustup.rs/) |
| C/C++ build tools | Compile native dependencies used by Rust crates; Linux `cc` must accept `-fuse-ld=mold` (GCC 12.1+ or a compatible Clang driver) | [GCC binaries](https://gcc.gnu.org/install/binaries.html) or your cluster module guide |
| Mold and `ld.mold` | Link Linux native builds | [Mold installation](https://github.com/rui314/mold#installation) |
| NVIDIA driver and a CUDA-capable node | GPU runs only | [JAX installation](https://docs.jax.dev/en/latest/installation.html) |
| upstream `regenie` | Produce Step 1 prediction lists for `--pred` | [REGENIE installation](https://rgcgithub.github.io/regenie/install/) |
| SLURM | Cluster job submission | [SLURM `sbatch`](https://slurm.schedmd.com/sbatch.html) |

`just` is not required to run `g`; it is a development task runner for this repository.
Linux source builds use the `cc` compiler driver with Mold by default. Cargo
uses up to 30 build jobs unless `CARGO_BUILD_JOBS` or `--jobs` overrides it.
Cargo 1.97's repository-level warning policy treats warnings from local Rust
packages as errors while leaving dependency warnings informational.
Run `just doctor` to verify that the installed compiler driver can invoke Mold.

## Supported Platforms

| Platform | Status |
| --- | --- |
| Linux source checkout | Primary supported install path. |
| Linux GPU node with compatible NVIDIA driver | Supported through the base CUDA-enabled JAX dependency. |
| Shared Linux cluster without root | Supported when the checkout, `.venv/`, and caches are user-writable. |
| macOS | Untested for production scans; CPU-only development may work if the native extension builds locally. |
| Windows | Unsupported and untested. |

Known unsupported distribution modes:

- PyPI package: not published.
- Conda package: not published.
- System Python or shared Conda base install: not recommended.

## Install a Local Build

Use a fresh directory and the full path to one artifact. A Linux x86-64
wheel requires a compatible CPU, glibc and C++ runtime. To compile locally,
substitute the source archive (`.tar.gz`) for the wheel below. The source
build requires Rust and Cargo 1.97.1, C and C++20 compilers, and access to
the build dependencies. The checkout's Cargo settings for Mold and native
CPU optimization are omitted from the archive.

```bash
artifact=/path/to/g-build.whl
sha256sum "$artifact"
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python "$artifact"
.venv/bin/g --help
.venv/bin/g regenie --help
```

Record the artifact hash and source revision alongside your results. Several
pre-release builds can carry the same version. Both distributions embed the
instructions from `PACKAGE.md`. Use `.venv/bin/g` directly in this directory.
The public example, `just` recipes and Workbench tooling require a checkout
of the matching revision.

## Verify The Install

Verify the command surface from the same checkout and
environment that will run the scan:

```bash
uv run g --help
uv run g regenie --help
uv run python -c "import g; print(g.__name__)"
```

## CPU Install From Source

Clone the repository, let `uv` install the required Python version, and sync only runtime
dependencies:

```bash
git clone https://github.com/kirilledition/g.git
cd g
uv python install 3.14
uv sync --python 3.14 --no-dev
uv run g --help
uv run g regenie --help
```

`uv sync` creates `.venv/` inside the checkout and installs the local project there. Re-run
`uv sync --python 3.14 --no-dev` after pulling a new commit.

Use `--frozen` when you want `uv` to enforce the checked-in lockfile without changing it:

```bash
uv sync --python 3.14 --no-dev --frozen
```

First checks after install:

```bash
uv run g --help
uv run g regenie --help
```

## GPU Install From Source

First make sure the cluster node or workstation has a compatible NVIDIA driver. CUDA-enabled JAX
is a base project dependency, so no separate GPU dependency group is required:

```bash
git clone https://github.com/kirilledition/g.git
cd g
uv python install 3.14
uv sync --python 3.14 --no-dev
uv run python -c "import jax; print(jax.devices())"
```

The supported production pair is exactly `jax==0.11.0` and `jaxlib==0.11.0`.
The base environment pins JAX with its CUDA 12 extra; JAX 0.11.0 package
metadata constrains jaxlib and the CUDA plugin to the same release. CUDA 12 is
intentional: it supports the V100 GPUs and R535 driver deployed on the primary
gauss/landau path, while JAX's CUDA 13 wheels require an R580-or-newer driver
and compute capability 7.5 or newer. `g` rejects a different JAX/JAXlib pair
before backend construction, including when a production job uses
`uv run --no-sync`. Recreate a drifted environment with `uv sync --frozen`.
If JAX does not list the expected GPU, compare the installed extra with the
current [JAX installation matrix](https://docs.jax.dev/en/latest/installation.html),
then adjust the environment before measuring performance.

Select GPU execution in a config file:

```toml
[compute]
device = "gpu"
```

Use `device = "cpu"` for CPU execution. CPU mode is installed by the base runtime dependencies.

## Run Your GWAS

`g` implements REGENIE Step 2 over BGEN input. It does not implement Step 1, so create the Step 1
prediction list with upstream `regenie` first and pass that file with `--pred`.

Minimal CPU shape:

```bash
uv run g regenie \
  --config cpu.toml \
  --qt \
  --bgen /path/to/genotypes.bgen \
  --sample /path/to/genotypes.sample \
  --phenoFile /path/to/phenotypes.tsv \
  --phenoCol phenotype_name \
  --covarFile /path/to/covariates.tsv \
  --covarCol age --covarCol sex \
  --pred /path/to/regenie_step1_pred.list \
  --out /path/to/output/g_regenie2
```

Here `cpu.toml` contains `[compute] device = "cpu"`. Result output is always a
chunked Parquet dataset.
For a GPU run, use a config with `[compute] device = "gpu"` and submit it on a GPU node rather than a login node.

See [Quickstart](quickstart.md) for quantitative and binary command examples, [CLI](cli.md) for
supported flags, [Input Files](input-files.md) for input contracts, and
[Output Files](output-files.md) for artifact expectations.

## Linux Cluster Without Root

On shared clusters, keep the checkout and caches in a user-writable filesystem such as `$SCRATCH`
when available:

```bash
mkdir -p "${SCRATCH:-$HOME}/gwas-engine" "${SCRATCH:-$HOME}/.cache/uv"
export UV_CACHE_DIR="${SCRATCH:-$HOME}/.cache/uv"
export UV_LINK_MODE=copy

cd "${SCRATCH:-$HOME}/gwas-engine"
git clone https://github.com/kirilledition/g.git
cd g
uv python install 3.14
uv sync --python 3.14 --no-dev
```

If your site provides environment modules, load `git`, Rust/Cargo, and GPU-driver-compatible CUDA
modules before running `uv sync`. If it does not, use the user-local installers linked in
[External Tools](#external-tools). Avoid `sudo` and avoid installing into a shared system Python.

Generic GPU SLURM job shape:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=g-regenie2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -euo pipefail

cd /path/to/g
export UV_CACHE_DIR="${SCRATCH:-$HOME}/.cache/uv"
export UV_LINK_MODE=copy

uv run --no-sync g regenie \
  --config /path/to/gpu.toml \
  --qt \
  --bgen /path/to/genotypes.bgen \
  --sample /path/to/genotypes.sample \
  --phenoFile /path/to/phenotypes.tsv \
  --phenoCol phenotype_name \
  --pred /path/to/regenie_step1_pred.list \
  --out /path/to/output/g_regenie2
```

Adjust scheduler options for your cluster. Do not run GPU scans or large CPU scans on a login node.

## Development Installation

Development workflows use `just`, development dependency groups, local checks, and sometimes the
repository's SLURM wrappers. Start with the development documentation instead of the consumer flow:

- [Development](../development/index.md)
- [No-Nix Development](../development/no-nix-development.md)
- [Server Gauss SLURM](../development/server-gauss-slurm.md)

Common development setup:

```bash
just dev-bootstrap
just doctor
just check-local
```

GPU-capable development setup:

```bash
just dev-bootstrap-gpu
just doctor-jax
```

Documentation dependencies also belong to the development flow:

```bash
uv sync --group docs
just docs-build
```
