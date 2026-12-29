# Chromosome 22 experiments

Read the [performance report](RESULTS.md), [timings and process memory](measurements.csv) and [startup notes](startup.md). The measurements are historical. The CSV contains only the experiment labels, iteration numbers, elapsed time and peak memory.

[benchmarks.patch](benchmarks.patch) restores the benchmark harness, trial scripts, helpers and a CPU configuration template under `results/perf-e2e952a6/`. The [separate source snapshots](../variants/) preserve the alternatives tested against `e2e952a6`. The merged implementation is available at `93754d2a`.

## Restore

In a fresh clone on `handoff/2026-12-29`, run from the repository root

```bash
git apply --check handoff/perf/benchmarks.patch && git apply handoff/perf/benchmarks.patch
git apply --include='results/upgrade-c2aa48c/selected-chr22/*/*.toml' handoff/upgrade/upgrade.patch
```

Skip the second command if you restored the full upgrade patch. The archived templates use paths relative to the repository root. Machine-specific paths were removed. Inspect each historical script before use. Some write to a trial source tree, assume a particular series of earlier runs or expect shell variables from a parent script.

## Run a CPU trial

Use the project Nix environment. Prepare the public chromosome 22 fixtures, simulated traits and REGENIE step 1 predictions locally. Inspect `results/perf-e2e952a6/small/cpu/bt_score/4-final-2048/hot_01.toml` and confirm that the referenced inputs exist. With a working release environment the following runs one score-only scan with a fresh output directory.

```bash
nix develop --command just dev-bootstrap
nix develop --command just dev-install-release
nix develop --command bash results/perf-e2e952a6/cpu-score.sh 1536
```

## Paired and GPU runs

- Build the original and optimized releases separately at `e2e952a6` and `b4910a77`. Place the corresponding Python package and its matching native extension at `results/perf-e2e952a6/variants/{base,final}/g/`. The scripts expect `_core.abi3.so` in each package.
- Regenerate the comparison tables under `results/upgrade-c2aa48c/selected-chr22/` before using `verify.py`. The TOML templates alone cannot provide these tables. See the [dependency experiments](../upgrade/) and [profiling notes](../profile/).
- `recheck.sh` requires both CPU and NVIDIA GPU execution. For the external comparisons, recreate the REGENIE reference files locally. When the simulated quantitative phenotype differs from the golden fixture, `external_check.py` expects its independently verified checksum in `GWAS_ENGINE_QT_SHA256`.
- To repeat the inflate test, use the [CUDA change](../variants/cpp/inflate.patch) at the baseline and copy the patched `crates/genotype-cuda/native/packed8_deflate_ffi.cc` to `results/perf-e2e952a6/inflate/` before running the build script.
- `check-report.py` refers to the original compiled binaries, logs and output directories. These are excluded from the archive. The historical results were not remeasured for this snapshot.
