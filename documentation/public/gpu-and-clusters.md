# GPU And Clusters

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | main branch as of 2026-07-19 GPU and cluster operation | Public user docs |

`g` executes statistical kernels through JAX. Choose the target device in TOML:

```toml
[compute]
device = "gpu" # or "cpu"
```

The [source installation](installation.md#gpu-install-from-source) includes
CUDA-enabled JAX. A workstation with a compatible NVIDIA driver can run
`g` directly. On a managed cluster, request a GPU allocation first.

GPU acceleration is workload-dependent. Single-trait runs can be limited by BGEN decode, host-device
transfer, or output writing rather than JAX compute.

## Cold, Warm, And Steady-State Runs

The first process on a node may pay for Python import, JAX backend
initialization, and JAX compilation. A later run with the same shapes and cache
policy can be faster. Treat these as different measurements:

| Run class | What it measures |
| --- | --- |
| Cold process | Startup, JAX initialization, compilation, decode, compute, and output. |
| Warm cache | Reused compilation artifacts when always-enabled persistent-cache entries match. |
| Steady state | Chunk decode, transfer, compute, and writer throughput after startup effects. |

The persistent cache is always enabled and defaults to
`<platform temporary directory>/<user>/g-jax-cache`.
`[compute].jax_cache_dir` overrides that location. Put overrides on local or
fast user-writable storage, and do not share CPU cache artifacts across nodes
with different CPU features.

## When GPU May Not Help

GPU execution is not automatically faster. CPU can match or beat GPU for small
or I/O-bound runs when:

- the scan has one phenotype and few variants;
- BGEN decode or sample alignment dominates;
- host-to-device transfer dominates compute;
- Parquet writing dominates runtime;
- approximate-Firth candidate density is low enough that GPU work is sparse;
- the command repeatedly changes shapes and recompiles.

## Probe the JAX Runtime

On a workstation, open the environment you will use for the scan. On a cluster,
run the same checks inside the job allocation. From a synced source checkout, run

```bash
nvidia-smi
JAX_PLATFORMS=cuda uv run --no-sync python -c "import jax; print(jax.devices('gpu'))"
uv run --no-sync g regenie --help
```

Expect a CUDA device such as `CudaDevice(id=0)`. If the probe fails, check the
NVIDIA driver and whether `CUDA_VISIBLE_DEVICES` hides the card. Restore the
locked environment with `uv sync --frozen` if dependencies have drifted.

Set `device = "gpu"` in the scan's `[compute]` section. Run
`uv run --no-sync g regenie --config gpu.toml` with your complete configuration.
Check the log for `Selected JAX platform cuda` and `JAX GPU validation succeeded`.
A NixOS smoke test with generated inputs is in the
[development guide](../development/index.md#local-gpu-check-on-nixos).

## Generic SLURM GPU Job

Install and sync the checkout before submitting the job. Inside the batch script, use
`uv run --no-sync` so the job uses the already-created `.venv/` instead of trying to change the
environment while the scan is running:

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
  --phenoCol phenotype_continuous \
  --pred /path/to/regenie_step1_qt_pred.list \
  --out /path/to/output/g_gpu_regenie2
```

Adjust `#SBATCH` options for your site's partitions, accounts, GPU resource syntax, and memory
policy.

## Generic SLURM CPU Job

Large CPU scans should also run on a compute node rather than a login node:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=g-regenie2-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -euo pipefail

cd /path/to/g
export UV_CACHE_DIR="${SCRATCH:-$HOME}/.cache/uv"
export UV_LINK_MODE=copy

uv run --no-sync g regenie \
  --config /path/to/cpu.toml \
  --qt \
  --bgen /path/to/genotypes.bgen \
  --sample /path/to/genotypes.sample \
  --phenoFile /path/to/phenotypes.tsv \
  --phenoCol phenotype_continuous \
  --pred /path/to/regenie_step1_qt_pred.list \
  --out /path/to/output/g_cpu_regenie2
```

## Cluster Notes

- Do not run GPU scans or large CPU scans on a login node.
- Keep `UV_CACHE_DIR` and run output on user-writable storage with enough quota.
- Use `UV_LINK_MODE=copy` on shared filesystems where hardlinks or reflinks are unreliable.
- Run `uv sync` before submitting production jobs, then use `uv run --no-sync` inside batch jobs.
- Use upstream `regenie` to create Step 1 predictions before running `g` Step 2.

The gauss development-server recipes and benchmark wrappers are documented in
[Server Gauss SLURM](../development/server-gauss-slurm.md).

## Runtime Knobs

Important runtime knobs include:

| Setting | Purpose |
| --- | --- |
| `--bsize` / `[trait].bsize` | Variants per chunk. |
| `[compute].device` | JAX execution target. |
| `[compute].mixed_genotype_delivery` | Allow [per-block format selection](configuration.md#mixed-genotype-delivery) for zlib BGEN on GPU. |
| `[compute].cpu_threads` | Native Rayon worker count. |
| `[compute].multi_phenotype_sample_mode` | Per-phenotype or shared complete-case sample alignment. |
| `[output].writer_threads` | Pin the worker count or omit it for [automatic sizing](performance-guide.md#parquet-output). |
| `[compute].firth_batch_size` | Binary approximate-Firth batch size. |
| `[compute].jax_cache_dir` | Override for the always-enabled persistent JAX compilation cache directory. |

The engine controls scheduler queue depths, packed8 compatibility checks,
decode tiling, and Parquet grouping and compression internally.

GPU runs that use packed8 for zlib-compressed BGEN blocks require the
installed nvCOMP runtime. This includes mixed runs with eligible blocks.
CPU runs and GPU groups using only host dosage or a non-zlib encoding
skip nvCOMP initialization. A source installation must therefore preserve the locked
`nvidia-libnvcomp-cu12` 5.3 dependency for Linux x86-64 GPU execution. This path
requires an NVIDIA driver exposing CUDA driver API 12.2 or newer and a device
with compute capability 7.0 or newer. An eligible zlib packed8 run fails with a
specific initialization error when those requirements or nvCOMP are missing;
it does not silently replace the requested device decode with host decode.

The supported production runtime is exactly `jax==0.11.0` with
`jaxlib==0.11.0`, and its GPU install deliberately uses the CUDA 12 extra on
gauss/landau. The node's V100 GPUs expose compute capability 7.0 through an
R535 driver; JAX's CUDA 13 wheels require compute capability 7.5 and an
R580-or-newer driver. Upgrade the cluster hardware and driver before changing
the project to the CUDA 13 extra.

Binary approximate-Firth GPU runs use CUDA for component evaluation and
for the inner pseudo-logistic loop at widths of 64 or 129 through 16,384
sample positions. Other widths retain the JAX inner loop. The CUDA kernels require
driver API 12.2 or newer and compute capability 7.0 or newer. Selection is
automatic and independent of nvCOMP. If the capability check or either
target registration fails, `g` continues the GPU run with JAX for both
operations.
An unexpected CUDA module or launch failure after that selection is reported
as an execution error; `g` does not change implementations inside a compiled
solver lifecycle.

Fair performance comparisons require equivalent statistical modes. Compare score-only to score-only,
and compare approximate Firth only when both tools use approximate Firth with the same fallback
threshold.

For broader tuning and measurement guidance, see [Performance Guide](performance-guide.md).
