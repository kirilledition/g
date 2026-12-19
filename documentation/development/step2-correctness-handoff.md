# Step 2 correctness review and server qualification

This is a work in progress based on [PR 212](https://github.com/kirilledition/g/pull/212) at `9e6c7449b67e3cc74d9d36d3f9eb1111547e3db4`. Compare the changes against that revision first. The baseline includes the QT LOCO scale correction. Preserve the original run outputs and test inputs.

**Evidence at handoff.** Independent synthetic arithmetic and source review established the counterexamples below. The new Rust, JAX, CLI, Parquet and upstream comparisons still require execution. Report CI and server results separately with the tested SHA. No cohort or speed result follows from these examples.

## First server pass

1. Check the current PR status, read `AGENTS.md`, the development style guide and `Justfile`. Use an isolated worktree at the branch tip. Keep the existing checkout and other worktrees intact. Run builds and tests in compute allocations according to site policy. Separate the two revisions' environments and compiled extensions.
2. Run the CPU checks below. Resolve build, type, formatting and test errors first. Keep the numerical tolerances and the independent expected values fixed unless new evidence justifies a documented correction. Ask before changing regression formulas or adding dependencies.
3. Compare unmodified upstream REGENIE and both revisions of g on identical inputs. Run the public three-chromosome example and the two synthetic traits. Use fresh output directories, disable resume, and record the exact binary hashes, input digests and comparison reports. Preserve failing runs.
4. Repeat on a GPU compute node. Capture the actual device, genotype decode route, candidate counts, native component registration and evidence of kernel execution. A CPU fallback or skipped native case cannot qualify the CUDA path.
5. Return one table per model with variant counts, tested/failed rows, status mismatches, sign errors, median/p99/max errors for BETA, SE, CHISQ, LOG10P and A1FREQ, threshold changes at 0.05 and 5e-8, and Firth membership by full variant key. Include any discrepancies, commands, job IDs, outstanding risks and safe aggregate evidence. Do not merge or publish restricted inputs, per-participant data or raw cohort outputs.

### CPU checks

From a clean Linux worktree, inside a CPU allocation, choose a new absolute scratch path in `RUN`. Some Just recipes format files. Inspect changes after running them.

```bash
set -euo pipefail
: "${RUN:?Use a fresh absolute scratch directory outside the repository}"
mkdir -- "$RUN"
git rev-parse HEAD
git status --short
nix develop --command uv sync --group dev --frozen
nix develop --command just rust-test
nix develop --command env JAX_PLATFORMS=cpu G_REGENIE_PARITY_DEVICE=cpu uv run --no-sync pytest -q \
  tests/test_firth_allele_symmetry.py tests/test_firth_candidate_capacity.py \
  tests/test_regenie2_binary_pipeline.py tests/test_regenie2_linear.py tests/test_qt_status.py \
  tests/test_jax_backend.py tests/parity tests/tooling/test_bgen_integrity.py \
  tests/tooling/test_paper_matrix.py tests/tooling/test_g_regenie.py \
  tests/test_workbench_profile.py tests/test_workbench_outputs.py tests/test_workbench_runner.py
nix develop --command just check
nix develop --command just test
nix develop --command just paper-open "$RUN/open-cpu" --threads 2 --skip-gpu
nix develop --command just docs-build
git diff --check
git status --short
```

For the baseline counterexample, restore the development environment after the docs build. Copy only the new standalone test module `tests/test_firth_allele_symmetry.py` into the isolated baseline worktree and run it against the baseline extension. Verify the resolved `g._core.__file__` before testing. The expected failing check is the reversed dosage row. If the failure is absent, log the exact allele mean, oriented dosages, MAC, zero and carrier counts, branch, fitted offsets, score, convergence and output before drawing conclusions.

### Reproduce the two BGEN records for both executables

The following uses only the test generator. It writes an Oxford sample file, synthetic dosages, two traits, one balanced covariate, zero predictions and separate one-trait manifests. Generate once and reuse the same absolute inputs across revisions. Set `FIXTURE` to a fresh directory without whitespace.

```bash
export FIXTURE="$RUN/flip-inputs"
nix develop --command uv sync --group dev --frozen
nix develop --command uv run --no-sync python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

import tests.test_firth_allele_symmetry as fixture

root = Path(os.environ["FIXTURE"]).resolve()
root.mkdir()
forward = fixture.encode_variant(b"flipA", 100001, b"A", b"G", [(204, 51)] * 120 + [(255, 0)] * 80)
reverse = fixture.encode_variant(b"flipB", 100002, b"G", b"A", [(0, 51)] * 120 + [(0, 0)] * 80)
fixture.write_binary_inputs(root, [forward, reverse])
loco = root / "zero.loco"
for trait in ("nominal", "strong"):
    predictions = root / f"{trait}.list"
    predictions.write_text(f"{trait} {loco}\n")
    inputs = {
        "dataset": f"Synthetic orientation control {trait}",
        "chromosomes": ["22"],
        "expected_variant_count": 2,
        "sample_count": 200,
        "case_count": 100,
        "control_count": 100,
        "bgen": "flip.bgen",
        "sample": "flip.sample",
        "covariates": "covariates.tsv",
        "covariate_columns": ["balance"],
        "bt_column": trait,
        "bt_phenotypes": "traits.tsv",
        "bt_predictions": predictions.name,
        "bt_loco_sha256": hashlib.sha256(loco.read_bytes()).hexdigest(),
    }
    (root / f"{trait}.json").write_text(json.dumps(inputs, indent=2) + "\n")
PY
```

Set `REGENIE` to the absolute path of an official binary. Choose a unique output prefix `ATTEMPT` for each revision, device and reference version. Run both traits even if the first fails. The older harness does not check the declared LOCO hash. Retain each version's raw output for independent comparison.

```bash
: "${REGENIE:?Set the upstream executable path}" "${ATTEMPT:?Set a fresh output prefix}"
failed=0
for trait in nominal strong
do
  nix develop --command uv run --no-sync python -m tooling.benchmark.paper_matrix \
    --inputs "$FIXTURE/$trait.json" --out "$ATTEMPT-$trait" --regenie "$REGENIE" \
    --threads 2 --skip-gpu --modes bt_score bt_firth || failed=1
done
test "$failed" -eq 0
```

### GPU and frozen-reference checks

Repeat the previous commands without `--skip-gpu` on a GPU allocation, with new output roots. Run `nix develop --command just paper-open "$RUN/open-gpu" --threads 2`. For GPU synthetic tests run `nix develop --command env JAX_PLATFORMS=cuda G_REGENIE_PARITY_DEVICE=gpu uv run --no-sync pytest -q tests/test_firth_allele_symmetry.py`. Check the CPU and GPU comparison reports separately. If the hash-pinned external data are available, run `nix develop --command just test-parity-required`. Report missing fixtures as blocked. Never replace golden outputs to get a pass.

The scalar CUDA test requires registration inside the same process before enabling `GWAS_ENGINE_TEST_NATIVE_CUDA_FIRTH=1`. Verify native and plain JAX execution separately. Include compact storage boundaries at 63, 64 and 65 carriers. Compare v4.1 and v4.1.3 on common LOCO inputs, recording the build and version separately. Keep the patched reference diagnostic only.

## Independent numerical expectations

For 120 dosages of 0.2 and 80 zeros the observed minor allele count is 24. The reverse coding is 120 dosages of 1.8 and 80 twos. The former preliminary zero counts were 80 and 200. After allele orientation the correct zero count is 80 for both. The nonzero fraction exceeds one half, so both use the full sample. The likelihood's carrier threshold is a separate test.

The balanced design has zero null log odds and projected genotypes 0.08 and −0.12. With projected dosage x, probability p = sigmoid(βx) and binary label y, maximize the sum of yβx − log(1 + exp(βx)) plus half the log of the sum of x²p(1 − p). The likelihood ratio compares this objective with its value at zero on the same subset. The values below come from an independent one-dimensional root solve and integration of the normal tail.

| Trait | Cases by group | Score χ² | Full β | Full SE | Full χ² | Full P | Carrier-only P |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nominal | 67/120, 33/80 | 4.083333 | 2.922875 | 1.460640 | 4.075768 | 0.0435025 | 0.202609 |
| strong | 80/120, 20/80 | 33.333333 | 8.881958 | 1.602942 | 34.287867 | 4.75336e-9 | 2.41741e-4 |

Require opposite beta signs, complementary allele frequencies, identical N, SE, χ², P, successful correction and identical threshold decisions. The last column is a diagnostic of the wrong branch for these two records.

| Additional check | Independent target |
| --- | --- |
| Half nonzero, then two masked genotypes | Carrier-only χ² 11.672156, then dense χ² 23.710921 after imputation |
| Observed MAC 50 − 2/255 versus exactly 50 | Carrier-only χ² 3.900489, then dense χ² 4.862601 |
| 50 calls at 0.2, 50 at 0.8 and 100 zeros | Exact MAC 50. Floating accumulation can give 49.99999999999995 or 50.00000000000013. Require the dense branch for both orders |
| Constant QT dosage of 0.5 with intercept, N=8 | True residual variance zero. A rounded projection can leave 1.1920929e−7. Require score/failed |
| QT without intercept, centered alternating covariate, y=(1,1,3,3), g=1.5 | β=4/3, χ²=2.4 |
| 200-sample two-record synthetic BGEN with header M reduced to one | Reject any trailing record before analysis |

## Remaining release checks

- Stress general QT collinearity with N=98,304, X=[1,a], alternating a=−1,+1, y repeating 1,1,−1,−1, g=1+a and zero LOCO. Require failure in narrow and wide batches. Measure float32 projection error against explicit float64 residuals. Repeat with a covariate shifted by 10⁸. No blanket variance-tolerance change.
- Check the ordered external sample file against an independent source. Opaque embedded identifiers do not define a universal FID/IID mapping. Verify real sample intersections, controls, cases, variant keys, coding, missing values and nonzero LOCO variability locally.
- Validate correction capacity, integer MAC, invalid QT rows, paired input hashes, equal invalid values and per-key failures. Use fresh runs for evidence. Parts from earlier unbound plans are incompatible. Independently test interruptions, process death and concurrent writers on the target filesystem. Footer identity alone cannot detect damage to Parquet data pages.
- Keep full-genome bounded-memory comparison, representative cohort calibration, fresh upstream controls and performance measurements separate. Time matched successfully validated scans through process exit, balance order, separate sparse and dense regimes and cold and warm caches, and measure peak RAM and VRAM. Report the overhead of the new reductions.
