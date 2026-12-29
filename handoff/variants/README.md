# Performance experiments from e2e952a6

Each patch starts at `e2e952a6617723a4c1128aa4bf0d8c987f1913ba`.
Run these commands from the directory containing this README in the archive checkout.

```sh
patch="$PWD/python/tiled.patch"
tree="$(git rev-parse --show-toplevel)/../g-worktrees/resume-tiled"
git worktree add -b resume-tiled "$tree" e2e952a6617723a4c1128aa4bf0d8c987f1913ba
git -C "$tree" apply --check "$patch"
git -C "$tree" apply "$patch"
git -C "$tree" diff --stat
```

Choose a fresh branch and worktree for each alternative. Rebuild native extensions before testing Rust or C++ changes.

- `python/` holds 24 distinct changes to `src/g`. The Python sources in `base`, `memory`, and `simple` match the base commit. The CPU copies of `combined`, `compact`, and `reverse` match their respective Python patches.
- `python/final.patch` matches the Python package in `93754d2a`. Check out that commit to recover the complete integrated change, including native code and tests.
- `rust/` holds the independent `native`, `memory`, and `simple` snapshots. The `memory` snapshot covers the eleven files retained for that trial.
- `cpp/inflate.patch` changes the project's CUDA adapter. Set `G_NVCOMP_INFLATE_FIRST` to `4096`, `8192`, or `16384` before starting the benchmark process.

All 28 patches passed `git apply --check` and reproduced the saved source files byte for byte on the base commit. The archive excludes compiled extensions, runtime outputs and datasets. These checks cover source restoration only.
