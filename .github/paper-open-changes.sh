#!/usr/bin/env bash
set -euo pipefail

# Include both sides of a rename across the comparison boundary.
changed=$(git diff --name-only --no-renames "$@" -- \
  .github/workflows/pr-ci.yml .github/paper-open-changes.sh Justfile \
  .cargo build.rs Cargo.toml Cargo.lock CITATION.cff PACKAGE.md rust-toolchain.toml .python-version pyproject.toml uv.lock \
  src crates native vendor tooling/benchmark tooling/common tooling/server tooling/workbench \
  tooling/data/all_of_us_inputs.py \
  tests/parity tests/test_regenie2_parity.py reference/regenie-patched/example)
if [[ -n "$changed" ]]; then
  echo "run=true"
fi
