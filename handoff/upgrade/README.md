# Dependency and runtime experiments

The baseline is `c2aa48c648812e955957f585e73c43a9b62ff97e`.
The selected build is `b048d2cb709232147fb6acb994da6ba0a1094be0`.
The Russian report in `results/upgrade-c2aa48c/RESULTS.md` describes the experiments
and aggregate timings. Some supporting notes and scripts describe intermediate
candidates, including JAX 0.12.2. The selected build uses JAX 0.11.1.

## Restore the files

Set `patch` to the absolute path to the adjacent `upgrade.patch`. From the root of
a clean checkout, run

```bash
git apply --check "$patch"
git apply "$patch"
```

This only adds files under the ignored directory `results/upgrade-c2aa48c/`.
Keep the patch available when switching worktrees. Apply it separately in each
worktree that needs the experiments. To restore only the six 1KG chromosome 22
templates for the performance scripts, use this command instead of the full patch.

```bash
git apply --include='results/upgrade-c2aa48c/selected-chr22/*/*.toml' "$patch"
```

Run the scripts from the project root unless the individual experiment specifies
a different working directory. The CPU and GPU templates use relative paths
under `data/` and `results/`. Recreate the test inputs and REGENIE step 1 files
locally. No sample records, raw outputs, build products, logs, third-party
packages or cached release notes are bundled.

## Reconstruct an experiment

* For paired benchmarks, use the selected build and put a separate checkout of
  `c2aa48c6` at `../g-upgrade-baseline`. Prepare each development environment and
  its release extension before invoking `benchmark.sh`. Use fresh series names.
* The XLA source deltas apply to a copy of the selected build's `src/g` directory.
  Each delta starts from the same original sources. For example, run the following
  from the root of the selected build after restoring the archive.

  ```bash
  variant="results/upgrade-c2aa48c/xla-trial/stable"
  mkdir -p "$variant"
  git archive b048d2cb:src g | tar -x -C "$variant"
  git apply --directory="$variant" --check "$variant.patch"
  git apply --directory="$variant" "$variant.patch"
  ```

  Repeat with `xla-trial/fmuladd`, `xla-trial/oldsigmoid` or `preview`. The
  `xla-trial/previous` tree used the selected Python sources unchanged. Build
  compatible native extensions separately. The earlier JAX version comparison
  used the `stable` delta and candidate-specific FFI headers.
* The CLI startup trials require a compatible native extension in each trial
  package. The compatibility check expects `python3.14` on the search path.
  The CUDA checks require the historical CUDA libraries and `clang-format`.
  Some scripts assume a specific CPU affinity, GPU, cached dependencies, a
  temporary Python environment or prior result directories. Inspect those
  settings before running on a different machine.
* The dependency audit includes its own summaries, package inventory and
  helper scripts. Some helpers download public release information. References
  to omitted local evidence are presented as plain text in the reports.

The archive was checked by applying it in an empty directory, validating the
TOML and script syntax, and comparing all four source deltas against the saved
experimental files. The benchmarks were not rerun during archival.
