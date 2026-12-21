# g — genome-wide association scans

`g` runs REGENIE Step 2 for quantitative and binary traits on Linux. It reads
Layout 2 BGEN genotypes with an Oxford sample file and writes Parquet results
for each phenotype. Prepare the matching Step 1 predictions with upstream
REGENIE before running a scan.

## Install a local build

Use Python 3.14 on Linux x86-64. Choose **one** artifact and set `artifact` to
its actual path. Record its SHA-256 and the source revision for your analysis.
Different pre-release builds can share a version number.

- **Wheel** (`.whl`). Choose a build compatible with your CPU, glibc and
  C++ runtime. The wheel contains a compiled extension.
- **Source distribution** (`.tar.gz`). Installation builds the extension on
  your machine. Provide Rust and Cargo 1.97.1, a C compiler and a C++20
  compiler. The build needs access to the Python and Cargo dependencies.

Run these commands in a fresh directory with `uv` available. Substitute the
source distribution path for the wheel path to build from source.

```bash
artifact=/path/to/g-build.whl
sha256sum "$artifact"
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python "$artifact"
.venv/bin/g --help
.venv/bin/g regenie --help
```

## Run a quantitative scan

Replace the example paths and column names with your own. The Oxford sample
file must follow the BGEN sample order. Use unique `FID` and `IID` pairs and a
fresh output prefix.

```bash
.venv/bin/g regenie \
  --qt \
  --bgen genotypes.bgen --sample genotypes.sample \
  --phenoFile phenotypes.tsv --phenoCol height \
  --covarFile covariates.tsv --covarCol age \
  --pred step1_pred.list \
  --out scan
```

Look under `scan.g/` for the phenotype's run directory. Check that its
`run_manifest.json` reports `completed` before reading the Parquet files in
`parts/`. For a binary score test, use `--bt` with a binary phenotype and
its Step 1 predictions. Add `--binary-fallback firth_approximate` to request
approximate Firth correction for selected variants.

CPU execution is the default. The runtime dependencies include CUDA-enabled
JAX even on CPU. For GPU execution, use a compatible NVIDIA driver and GPU.
Pass `--config gpu.toml` to `g regenie` with the following settings in that file.

```toml
[compute]
device = "gpu"
```

The full documentation, public example and `just` recipes require a checkout
of the [project repository](https://github.com/kirilledition/g) at the
revision used for your build.
