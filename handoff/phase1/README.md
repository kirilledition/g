# Restore the Phase 1 logistic parity experiment

The patch restores five uncommitted changes that let the Phase 1 recipes, scripts
and tests use `GWAS_ENGINE_DATA_DIR`. It applies to the original base
`4cbb34b468f86a10c35b405a85dd3ed579f5fdfc`. Its child
`59f03c5cbb9a1d450d18582f0b0af46597d05e65` contains the related PLINK BED
reader experiment.

Start at the root of a clean, full clone on the branch containing this archive.
Run these commands in the same shell to restore the edits on a new branch.

```sh
archive=$(git rev-parse HEAD)
patch=$(git ls-files -- '*phase1-logistic-parity-next.patch')
git switch -c resume-phase1-parity 4cbb34b468f86a10c35b405a85dd3ed579f5fdfc
git show "$archive:$patch" | git apply --check
git show "$archive:$patch" | git apply
git diff --stat
```

Expect five modified files with 10 insertions and 7 deletions. The edits remain
unstaged. Supply the test data separately before running the experiment.
