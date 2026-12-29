# Historical profiling and Nix experiments

`profile.patch` adds 28 files under the ignored `results/` directory. They include seven Russian reports and reproduction notes, Python and Bash scripts, and a synthetic Rust microbenchmark. The reports describe the original runs. Measurements depend on the machine and software versions.

## Restore

Run the following from the repository root in a clean checkout at the revision you want to study. Set `patch_file` to the absolute path of the saved patch in a separate checkout or copy.

```bash
git apply --stat "$patch_file"
git apply --check "$patch_file" && git apply "$patch_file"
```

Use ordinary `git apply` without `--index`. The restored files remain outside the Git index. Use a fresh checkout if a destination file already exists.

| Directory under `results/` | Revision to use | Contents |
| --- | --- | --- |
| `benchmark-9fe5dd1f` | `9fe5dd1f` | Earlier CPU and GPU timings, test conditions and a repeat command |
| `nixos-2a053b97` | `fac8bc97` | CPU toolchain validation after the change from `2a053b97` |
| `nixos-gpu-fac8bc9` | `c2aa48c6` | CUDA checks, parity comparisons and repeated runs after the change from `fac8bc97` |
| `profile-b048d2cb` | `b048d2cb` or `e2e952a6` | Profiling, Firth batch sizes, thread counts, repeatability, Python analysis and numeric conversion |

The Nix changes are preserved directly in Git. Use `git diff 2a053b97 fac8bc97` for the first change and `git diff fac8bc97 c2aa48c6` for the second.

## Requirements and scope

- For a self-contained synthetic benchmark, run `nix develop --command bash results/profile-b048d2cb/conversion/run.sh` at the profiling revision. This builds a Rust binary and writes a fresh `measurements.csv` in that folder. Preserve any existing measurements first.
- The full profiling suite needs a release build, CUDA, local inputs under `data/` and matching reference runs with TOML files and Parquet outputs under `results/upgrade-c2aa48c/selected-chr22/{cpu,gpu}/`. Read `profile-b048d2cb/REPRODUCE.md` before running `replay.sh`. Supply any optional profiling tools locally. The Python review scripts read locally generated captures from the adjacent `deep/deep_profiles/` directory.
- The Nix GPU comparison uses local REGENIE tables and logs under `results/nixos-gpu-fac8bc9/upstream/`. When the quantitative phenotype differs from the golden fixture, supply the independently verified expected SHA-256 through `GWAS_ENGINE_QT_SHA256`. The comparison fails without a matching digest. The repeat checker expects two completed output trees named `chr22/` and `final-chr22/`.
- Machine paths were made relative to the checkout. The additional phenotype checksum is now an environment variable. Raw input data, individual records, reference outputs, logs, traces, binaries and external tools are excluded. Some notes refer to those original local artifacts.
- The patch was applied in an empty directory and the restored contents compared byte for byte with the prepared files. Python and shell syntax were checked. The archived experiments were not rerun.
