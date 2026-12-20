# REGENIE Parity Suite

| Status | Applies to | Owner |
| --- | --- | --- |
| Three blocking gates | Full 1KG chromosome 22 Step 2 workflows as of 2026-07-20 | Correctness maintainers |

The parity suite compares production `g` results with independently generated
upstream REGENIE v4.1 outputs. Earlier `g` output may be used as a secondary
regression diagnostic, never as the sole oracle for a compatibility claim. A
workflow becomes release-blocking only when its metadata `gate_status` is
`blocking`.

The machine-readable record is `tests/parity/golden_metadata.json`. It pins the
reference version, exact commands, artifact hashes, row counts, supported native
CLI configuration, hashes for every workflow input, and statistic-specific
tolerances.

## Commands

The metadata and comparison-helper tests are login-node safe:

```bash
just test-local-focused
```

The three release-blocking quantitative, binary score-only, and binary
approximate-Firth runs are serialized GPU workloads and belong on `landau`:

```bash
just slurm-gpu-test-parity-required
```

The required recipe selects all workflows marked `parity_blocking` and sets
`G_REGENIE_PARITY_REQUIRE_DATA=1`, so missing fixture or oracle files fail
loudly. The full-data gate does not run on GitHub-hosted runners because the
protected fixture is unavailable there.
`GWAS_ENGINE_DATA_DIR` can point at a fixture tree outside the repository's
ignored `data/` directory. `G_REGENIE_PARITY_DEVICE` may override the recorded
`gpu` device only for a deliberate diagnostic run on an appropriate allocation.

`just test-parity` is useful for an explicitly requested local diagnostic: it
skips workflows with missing data. Do not run it on a login node merely because
the fixture happens to be mounted there.

## Synthetic carrier regression

The 80,140-sample imputation control is generated locally. It needs no
external fixtures. The fast suite covers the smaller allele reversals. CI
runs the larger 8-bit control separately on CPU because the fast selection
excludes `phase1_parity`. Run both tests on a CPU allocation with

```bash
JAX_PLATFORMS=cpu G_REGENIE_PARITY_DEVICE=cpu uv run pytest tests/test_firth_carrier_precision.py
```

For a GPU repeat on `landau`, use `JAX_PLATFORMS=cuda` and
`G_REGENIE_PARITY_DEVICE=gpu`. These tests use the same statistic-specific
bounds as the external comparisons. They target the carrier selection
boundary and do not estimate its prevalence.

## Mixed BGEN probability widths

The strict paper matrix checks the final BGEN before starting Step 2.
It decompresses each record and requires a single probability width,
unphased biallelic diploid calls and valid sample descriptors. This adds
one sequential preflight pass, shared by modes with the same input.
The check bounds stored blocks at 64 MiB and expanded blocks at 256 MiB.
It checks structure only. Use the native reader for probability validation.
Exploratory runs without `--strict` remain available to diagnose mixed inputs.

For an upstream comparison, check every record in the actual BGEN.
The [REGENIE reader](https://github.com/rgcgithub/regenie/blob/5ff08954c5ada4c8fd037a8d38cbb57acbf0dd01/src/Geno.cpp#L1826-L1851)
checks the first record when [selecting the 8-bit streaming path](https://github.com/rgcgithub/regenie/blob/5ff08954c5ada4c8fd037a8d38cbb57acbf0dd01/src/Geno.cpp#L1939-L1955).
That path [reads two bytes per sample](https://github.com/rgcgithub/regenie/blob/5ff08954c5ada4c8fd037a8d38cbb57acbf0dd01/src/Geno.cpp#L2241-L2278)
even when a later record declares a different probability width.

A synthetic binary control used 1,028 samples and 16 unphased variants,
four each at 8, 9, 16 and 32 bits. We prepended the same hard-call variant
at each of those four widths. The other 16 records were byte-identical
across the four files. With an 8-bit first record, REGENIE 4.1 and 4.1.3
reported `A1FREQ=0.875486` for one later variant in the score test. With a
9-, 16- or 32-bit first record, both reported `0.75`. The 4.1 run had no
missing test results in the 8-bit-first case.

This control demonstrates a possible reference error on one binary
fixture. It does not establish how often this occurs or validate mixed or
phased inputs for other runs. Use [independent panels by probability width](../public/compatibility.md#comparing-bgen-probability-widths)
and retain the original mixed file for diagnosis.

## Sample pairs in comparisons

Use unquoted, tab-separated tables with `FID` and `IID` as the first two
columns on the first line. Give the selected phenotypes and selected
covariates distinct names across the two tables. REGENIE 4.1 and 4.1.3
silently omitted a covariate that shared a selected phenotype name in a
synthetic control. With one further covariate and 128 participants this
changed five effect signs and three decisions at p < 0.05 across 32 variants.
The paired tools reject that ambiguity before selection. The name check
is case sensitive and ignores unselected columns.

REGENIE can identify participants by concatenating family and individual IDs
with an underscore. For example, the distinct pairs `(a_b, c)` and `(a, b_c)`
produce the same string. In a 128-sample synthetic control this changed the
selected sample size by one at every variant. The paper matrix and the
per-trait keep-file tool check all phenotype and covariate rows against
Oxford SAMPLE before intersecting the tables. A different pair that
serializes to an Oxford key stops preparation, including a row with missing
values. Ordinary underscores and unrelated extra rows remain valid. Resolve
the ambiguity in every source and regenerate the prediction files.

## Quantitative traits with partial sample overlap

`tests/test_qt_sample_masks.py` keeps the first quantitative trait fixed
and adds a second trait with a different sample selection. Each has 144
observations among 240 synthetic samples. Only 48 people have observations
for both. The target trait must retain its separate-run result when the
second trait is included in per-phenotype mode.

This is a deliberately constructed one-variant regression test. In a separate
REGENIE 4.1.3 check with `--ref-first`, the target alone gave a printed
`BETA` of 0.28125 and `LOG10P` of 1.47467. A joint run with both traits
gave 0.200893 and 1.14027. The nominal decision changed even though both
runs reported `N=144` and `A1FREQ=0.25`. The example demonstrates a possible
discrepancy. It cannot estimate its frequency.

To repeat the example from the repository root, use the frozen development
environment with g installed and set `REGENIE` to the official executable
(4.1.3 for the values above). Choose a new output directory.

```bash
uv run --no-sync python -m tooling.benchmark.mask_replay \
  --regenie "$REGENIE" --out results/overlap --device cpu
```

This command generates synthetic genotypes, phenotypes, covariates and
predictions. It does not train Step 1. Use `--device gpu` and a different
output directory for the CUDA check. Compare each trait to its own
single-trait result. The change in the REGENIE batch decision for the
first trait at 0.05 is an expected observation for this fixture.
REGENIE `--strict` selects the 48 complete cases. Its controls are
single-trait runs with `--keep` on precisely those people. The matrix's
`--strict` flag below instead enforces the evidence and device requirements.

Inspect `results.tsv` for the measurements, `checks.tsv` for each contrast,
`commands.json` for the exact invocations and `summary.json` for hashes and
replay status. A successful replay preserves the observed disagreement in
`checks.tsv` for the ordinary joint REGENIE run.

When testing a new workload, preserve the individual REGENIE outputs and
their ordered sample lists. Compare the target trait in `g` against that
individual reference before comparing grouped reference runs. Record sign
and threshold changes separately from absolute numerical differences.

## Golden Workflows

The quantitative oracle was generated with:

```bash
regenie --step 1 --bed data/1kg_chr22_full --phenoFile data/pheno_cont.txt --covarFile data/covariates.txt --qt --force-step1 --bsize 1000 --out data/baselines/regenie_step1_qt
regenie --step 2 --bgen data/1kg_chr22_full.bgen --sample data/1kg_chr22_full.sample --ref-first --phenoFile data/pheno_cont.txt --covarFile data/covariates.txt --qt --bsize 400 --pred data/baselines/regenie_step1_qt_pred.list --out data/baselines/regenie_step2_qt
```

Its 418,943-row output is
`data/baselines/regenie_step2_qt_phenotype_continuous.regenie` with SHA-256
`0c4782540b992d9f2163e2d1732ea0a9781e1816b23d80b8c893c3ad4ffab7b0`.

The binary score-only oracle was generated on `hilbert` with REGENIE v4.1. The
log records a start time of `Mon Jul 20 13:45:00 2026` and an end time of
`Mon Jul 20 13:45:10 2026`; REGENIE did not record the time zone.

```bash
regenie --step 1 --bed data/1kg_chr22_full --phenoFile data/pheno_bin.txt --covarFile data/covariates.txt --bt --cc12 --force-step1 --bsize 1000 --out data/baselines/regenie_step1
regenie --step 2 --bgen data/1kg_chr22_full.bgen --sample data/1kg_chr22_full.sample --ref-first --phenoFile data/pheno_bin.txt --covarFile data/covariates.txt --bt --cc12 --bsize 400 --pred data/baselines/regenie_step1_pred.list --out data/baselines/regenie_step2_score_only
```

Its 418,943-row output is
`data/baselines/regenie_step2_score_only_phenotype_binary.regenie` with SHA-256
`ba7278541d211a8ca446f5af3d45beba06030ad40f8124651db3038c196dac33`.
The pinned log SHA-256 is
`c4002866c86dd67ebe23fcb563f17488635b59547cc30baa3a8566730e2e0e5b`.
This workflow is release-blocking.

The binary approximate-Firth oracle was generated with:

```bash
regenie --step 1 --bed data/1kg_chr22_full --phenoFile data/pheno_bin.txt --covarFile data/covariates.txt --bt --cc12 --force-step1 --bsize 1000 --out data/baselines/regenie_step1
regenie --step 2 --bgen data/1kg_chr22_full.bgen --sample data/1kg_chr22_full.sample --ref-first --phenoFile data/pheno_bin.txt --covarFile data/covariates.txt --bt --cc12 --firth --approx --bsize 400 --pred data/baselines/regenie_step1_pred.list --out data/baselines/regenie_step2
```

Its 418,943-row output is
`data/baselines/regenie_step2_phenotype_binary.regenie` with SHA-256
`0b9dc124525b6fec63e1b0d3f446263c05f690862235bd84f51b1b3c77b6ed72`.
The pinned log records 17,938 corrections and zero correction failures.

Both binary gates were qualified on `landau` against the pinned full
chromosome oracle. The qualified source is commit
`68f831f9ba51e28140b281c786555e3af6c36d4f`; the pre-commit report identifies
its frozen parent `6ad69f40607c83fe95edb99d217e6195457975b1` and source-diff SHA-256
`8bf2ccce77b82dc793826048a259e2f4abfba9c99235ac623a9978d23a2b8fd7`.
JAX and jaxlib were 0.11.0, and the native-library SHA-256 was
`8265e3ad6f5a59cf607941ec67c78f5529b56e82cf1f9caca9a8d43e129b378c`.

The score-only maximum absolute differences were
`8.72401046753124e-6` (`BETA`), `9.53237915035654e-6` (`SE`),
`5.738945007305318e-5` (`CHISQ`), and `1.5566101074115934e-5`
(`LOG10P`). Approximate-Firth maxima were `8.72401046753124e-6`,
`9.53237915035654e-6`, `8.694763183569876e-5`, and
`1.5566101074115934e-5`, respectively. Both workflows matched all 418,943
variant keys, sample counts, schemas, and significance classifications.
Score-only produced no corrections or failures; approximate Firth matched the
expected 17,938 corrections and zero failures. Qualification reports are
generated under ignored `results/` paths and are not committed artifacts.

Before launching `g`, the suite verifies SHA-256 for the BGEN, Oxford sample
file, phenotype, covariates, Step-1 prediction list, and every `.loco` file
referenced by that list, as well as the upstream output and log. Referenced
paths must resolve within the configured data root. Approximate-Firth
correction and failure counts are parsed from the hash-pinned log; metadata is
checked against that parsed summary, and the production aggregate is compared
with the parsed values.

## Comparison Contract

Production is invoked through `g._core.cli.run` with 16,384-variant chunks,
eight output writers, telemetry off, and direct Parquet parts. The test reads
`*.run/parts/*.parquet`; it does not require the removed finalization path.

Rows are joined one-to-one by the composite key
`(CHROM, GENPOS, ID, ALLELE0, ALLELE1)`. This is required because IDs repeat in
the full chromosome fixture. Both source tables and the joined result must have
exactly 418,943 unique rows.

For finite values the assertion is strictly:

```text
abs(g_value - regenie_value) < absolute_tolerance
```

The pinned workflows require zero test failures. A successful row must have
finite statistics, positive `SE`, nonnegative `CHISQ` and `LOG10P`, and
`A1FREQ` in [0, 1]. Matching invalid values fail even if the NaN or signed
infinity masks agree. The sample count `N` must be positive and match exactly.
The sign of `BETA`, including zero, and the `p < 0.05` and `p < 5e-8`
classifications derived from `LOG10P` must agree exactly.

| Statistic | Quantitative | Binary score-only | Binary approximate-Firth |
| --- | ---: | ---: | ---: |
| `A1FREQ` | `1.0e-6` | `1.0e-6` | `1.0e-6` |
| `BETA` | `1.0e-3` | `1.0e-3` | `2.0e-3` |
| `SE` | `1.0e-3` | `1.0e-3` | `1.0e-3` |
| `CHISQ` | `1.5e-2` | `2.0e-2` | `3.0e-3` |
| `LOG10P` | `1.5e-2` | `2.0e-2` | `1.0e-3` |

These tolerances are exclusive bounds. A difference equal to the tolerance
fails.

The [REGENIE v4.1 single-phenotype writer](https://github.com/rgcgithub/regenie/blob/v4.1/src/Step2_Models.cpp#L2487-L2526)
marks failed tests with `TEST_FAIL` in `EXTRA`. Failure locations must match
native status by full key. The upstream `TEST=ADD` label gives no method for
successful corrections. The suite therefore compares native Firth selections
against candidates inferred from the hash-pinned binary score-only table
with identical input and prediction hashes. It compares `LOG10P` to
`-log10(0.05)` before correction. Six significant digits in the upstream
text give a half-unit rounding radius of `0.000005` at this threshold.
The report counts scores within that radius as ambiguous and excludes them
from the inferred candidate check only. A supplied score table with no
unambiguous decisions fails validation. The exact aggregate correction
and failure counts from the pinned log still apply to every row.

The historical qualifications above predate the stronger validity, frequency,
effect-sign and candidate checks. They require a fresh run to establish
agreement under this contract.

## Qualification Reports

After a completed full comparison, the suite writes one JSON artifact to:

```text
results/parity/qualification/<workflow>/<UTC timestamp>_<process ID>.json
```

`results/` is ignored. Set `G_REGENIE_PARITY_REPORT_DIRECTORY` to use another
ignored or temporary root. The report records the git commit and dirty-state
hashes, native-library and lockfile hashes, JAX/jaxlib versions, configured
device and TOML hash, input and reference hashes, individual and aggregate
Parquet hashes, output schema and column order, run-manifest/metadata hashes,
row/correction counts, and every observed maximum absolute difference with its
exclusive tolerance. Schema version 2 includes counts of jointly finite pairs,
NaN and signed infinity masks for each statistic. With no finite pairs, the
maximum is `null` and qualification fails. Failed qualifications retain the
assertion message in the report before pytest re-raises the failure.

## Agreement in the paper benchmark

The three paper modes use the exclusive tolerances in the table above. The
`A1FREQ` bound allows for upstream text precision and native float32 output.
`N`, the sign of finite effects, allele order and both significance decisions
must agree exactly. The maximum, median and 99th percentile use the jointly
finite pairs. The JSON report also records upstream, native and differing
mask counts for NaN and each sign of infinity. An upstream `NA` in a statistic
participates in the NaN mask. Matching masks cannot validate a successful test
with invalid values. [Native Firth failures](../../src/g/compute/regenie2_binary/correction.py)
mask all four statistics. Upstream v4.1 always masks `CHISQ` and `LOG10P`
on failure and can retain `BETA` and `SE`. In this case the keyed failure
decisions agree and raw numerical agreement fails. The discrepancy TSV keeps
`EXTRA`, the normalized upstream failure flag, native method and status,
and both sets of statistics. Every statistic needs at least one finite pair.

The matrix reports process execution independently of the comparison.
`gates` separates variant identity and sample counts, validity, numerical
agreement and decisions. A structural mismatch can leave later checks
`not_evaluated`. `coverage` counts reported tests, successes, failures and
rows excluded by the comparator on each side. It applies no row exclusions.
Upstream filters applied before writing a table require separate input and
log evidence.

A missing Firth log summary fails a Firth run, including when the native
correction count is zero. When both binary modes run, the Firth candidate
check uses the upstream score-only output from the same matrix invocation.
A standalone Firth comparison reports `firth_candidates.status=not_checked`
without score-only evidence. Such a run cannot establish candidate agreement.
Strict comparisons fail if the paired score table is absent or if its rounded
output leaves any Firth membership unresolved. The count of ambiguous rows
is separate from the count of demonstrably different decisions.

The strict matrix also pairs each native Firth output with the score-only
output from the same implementation. It checks full keys and sample counts
and uses the successful, finite double-precision score `LOG10P` to predict
each method, including failed corrections. The native check applies strict
`>` at the configured log-scale cutoff. It leaves the upstream ambiguity
check in force. Inspect `native_firth_candidates` for the threshold,
status and counts, and `parity-decisions.tsv` for individual decisions.
A standalone comparison without the native pair reports `not_checked`
for this check.

Duplicate or one-sided composite keys are written to `parity-key-differences.tsv`
inside the native output directory, with the row multiplicity on each side.
The report counts reversed allele pairs among one-sided keys. Other discrepancies
are written to `parity-statistic-differences.tsv` with both sets of values and a
flag for each violated criterion. Use the following review groups before making
a compatibility claim about a new cohort.

- Review MAC below 5, from 5 to below 20, and at least 20. The TSV estimates
  MAC from upstream `A1FREQ` and `N`. Resolve borderline counts and missing keys
  directly from the BGEN in the complete-case phenotype sample.
- Compare sites with zero and nonzero missing genotypes in that sample. Retain
  both reported `N` values. Verify the missingness mask from the BGEN when either
  implementation's definition of `N` is in question.
- Split discrepancies by upstream p-value into p ≥ 0.05,
  5 × 10⁻⁸ ≤ p < 0.05 and p < 5 × 10⁻⁸. For Firth, inspect score-only
  results near the correction threshold and compare the aggregate log totals.

Keep the original failed report when investigating a discrepancy. For Controlled
Tier data, keep variant-level TSVs and logs in the authorized workspace.

### Running the comparison

The [measured public example](step2-public-results.md) records the three CPU comparisons, the unmeasured GPU cells and the input size.

On a prepared Linux x86-64 checkout, `just paper-open results/open --threads 2 --skip-gpu`
fits upstream Step 1 on the public three-chromosome simulated dataset and runs
all three association modes on CPU. On a CUDA node omit `--skip-gpu` to run all nine
cells. Choose a new output directory for each run.

### Comparing large result tables

The matrix compares results in memory by default. To use SQLite for the
comparison, pass `--parity-scratch PATH` to `paper_matrix` or `just paper-open`.
Choose an existing, writable directory on local disk. For example, on a GPU
node with a prepared strict manifest and a private scratch volume, run

```bash
mkdir -m 700 /local/scratch/parity-01
uv run --no-sync python -m tooling.benchmark.paper_matrix \
  --inputs /analysis/inputs.json --out /analysis/attempt-01 \
  --regenie /tools/official/regenie --threads 4 --modes qt --strict \
  --parity-scratch /local/scratch/parity-01
```

The matrix checks that it can create a temporary directory before reading
the input manifest.
Each comparison uses a temporary subdirectory there. The SQLite check
of frozen keys against the REGENIE output also uses this directory
when specified. Otherwise that check runs beside the reference output.
Reserve space for the
SQLite database and indexes as well as the permanent outputs. The database
can contain variant-level results. Restrict access to the authorized users
and workspace. After an abrupt termination, remove any leftover temporary
subdirectories for that attempt once the process has stopped. SQLite may
also use the system temporary directory for sorting. For restricted data,
set both `SQLITE_TMPDIR` and `TMPDIR` to approved private local storage.

A completed comparison replaces its own evidence files and clears obsolete
`parity-key-differences.tsv`, `parity-statistic-differences.tsv` and
`parity-decisions.tsv` files. Use a fresh output directory to retain earlier
attempts. Mixed Parquet schemas and fractional `GENPOS` coordinates fail
comparison. If errors overflow, the report marks agreement as failed and
uses JSON `null` for unrepresentable summary values.

Disk I/O can slow comparison. Peak memory depends on the schema width,
the 8,192-row comparison batches and the decoder. There is no fixed memory
ceiling. The option leaves the timed Step 2 commands, inputs, thresholds,
strict checks, full TSV evidence and hash calculations unchanged.
`report.md` identifies the selected mode and `report.json` records
`"parity_storage": "sqlite"` when requested. Check each comparison status
to determine which checks actually ran.

### Strict publication comparison

Use the current preparation step and a GPU allocation for a complete comparison.

```bash
just paper-open results/open-strict --threads 2 --strict
```

`--strict` requires official REGENIE, g CPU and g GPU for each requested mode.
It rejects `--skip-gpu`, `--plan-only` and a request for `bt_firth` without
`bt_score`. The process still records evidence when individual executions
fail. Comparison starts once all processes have exited successfully, their
row counts have passed inspection, executable and native extension hashes are
available, and the input digests still match preflight. A successful strict
run has `strict=true` and `status=passed` in `report.json`. Record the official
Step 2 binary hash separately from Step 1 when testing multiple versions.

Before numerical comparison, strict runs validate each native
`run_manifest.json`, its execution plan hash, committed chunk ranges, Parquet
footers, part digests and decoded rows. The plan must identify the requested
phenotype, model, correction settings, covariates and ordered complete-case
selection. Its SAMPLE, phenotype, covariate, prediction list and LOCO hashes
must match preflight. The open BGEN identity is checked on the running host
alongside the full file hashes before and after execution. A copy on another
filesystem can have a different device or inode even when its bytes match.

The runtime and JAX policy must both specify the requested device. Each
verified native cell records its device, sample-set fingerprint, manifest
SHA-256 and execution plan hash under `native_evidence` in `report.json`.
These checks reject a CPU result relabelled as a GPU result. Establish
actual GPU kernel execution separately with runtime tracing.

The public preparation checks every ordered Oxford FID/IID pair against
`example_3chr.fam` from the pinned Step 1 panel. The manifest records that
file as `sample_order_source` and its file digest under the basename in
`source_sha256`. The `sample_order_sha256` digest covers each pair serialized
as UTF-8 FID, tab, IID, newline, in physical order. This cross-check detects
permutations between the files. When a BGEN embeds sample IDs, the matrix
also checks them against Oxford order, using either `FID_IID` throughout or
unique `IID` throughout. Without embedded IDs, two exports with the same
permutation can still agree on an incorrect order.

Strict input manifests also require `step1_receipt_sha256` for the adjacent
`step1-commands.json`. For each requested trait type the receipt must contain
a single successful Step 1 invocation with its command, trait and frozen
inputs. These include the selected columns, sample count, test chromosomes,
source and executable hashes, ordered sample evidence and SHA-256 digests
of the BGEN, sample, covariates, phenotypes, prediction list and LOCO.
Every recorded input must be present in the manifest with the same JSON
type and value, including nested entries. Use integers for counts. An
omitted field differs from `null`. Object key order is immaterial.

In strict mode the recorded command must specify Step 1 and exactly one
training panel. Use `--qt` for quantitative traits or `--bt --cc12` for
binary traits. Record `--phenoFile` and `--covarFile` with the paths used
by the analysis. Relative paths resolve from the receipt directory. Select
the same single phenotype and ordered covariates with `--phenoCol` and
`--covarCol` or their comma-separated `ColList` forms.

For each single-phenotype fit, record one `--out PREFIX` or `--out=PREFIX`.
The full path to `PREFIX_pred.list` and its absolute LOCO entry
`PREFIX_1.loco` must match the recorded prefix. A relative prefix resolves
from the directory containing `step1-commands.json`. Keep the direct outputs
of Step 1 in place. When comparing QT and BT together, they must have
separate prediction lists and separate LOCO files, including when both
phenotypes are named `Y1`. Hard links to a shared file fail the check.
Independent files with identical contents are allowed.

Before running Step 2, check the Step 1 commands and outputs and keep the
SHA-256 of the final `inputs.json` in a separate record. For example,
run `sha256sum /analysis/inputs.json` at preparation time. For a later
comparison, set `INPUTS_SHA256` from that record and run

```bash
uv run --no-sync python -m tooling.benchmark.paper_matrix \
  --inputs /analysis/inputs.json --strict --inputs-sha256 "$INPUTS_SHA256" \
  --out /analysis/attempt-02 --regenie "$REGENIE"
```

The optional `--inputs-sha256` requires strict mode. Supply it once with 64
lowercase hexadecimal digits. A mismatch exits with code 2 before probing executables
or creating the output directory. The report records the supplied digest
as `expected_inputs_sha256`. Even whitespace changes in the manifest require
a new review. Recomputing the digest from the file being checked defeats
this safeguard. An internally consistent replacement of both the inputs
and their receipts can otherwise pass. No digest can detect a model
assignment error already present when the trusted record was made.

Record the following basenames and lowercase SHA-256 digests in
`source_sha256` in both the input manifest and the frozen Step 1 receipt.

| Step 1 argument | Required source names |
| --- | --- |
| `--bed PREFIX` | `PREFIX.bed`, `PREFIX.bim`, `PREFIX.fam` |
| `--pgen PREFIX` | `PREFIX.pgen`, `PREFIX.pvar`, `PREFIX.psam`. The last two may each have a `.gz` suffix when the plain name is absent. Convert a `.pvar.zst` panel before Step 1. |
| `--bgen FILE` | The BGEN file and the files explicitly supplied via `--sample` or `--bgi`. |
| `--keep`, `--remove`, `--extract`, `--exclude` | Every file in each comma-separated list. Supply each option once. |

Choose distinct basenames for distinct sources. By default, strict mode
checks the recorded names and digests without requiring access to the
historical training panel. The ordered FAM and Step 2 inputs still undergo
local verification. The matrix never reruns Step 1 or infers which implicit
BGEN index was available during training.

To check the actual training files, add `step1_source_files` to
`inputs.json` separately from the frozen receipt. For example, a command
containing `--pgen training/panel --keep cohort.keep --extract markers.txt`
can use the following manifest fragment after copying the files to a new
machine.

```json
{
  "step1_source_files": {
    "panel.pgen": "archive/panel.pgen",
    "panel.pvar": "archive/panel.pvar",
    "panel.psam": "archive/panel.psam",
    "cohort.keep": "archive/cohort.keep",
    "markers.txt": "archive/markers.txt"
  }
}
```

With `--strict`, the map must cover every required basename for the requested
traits. Each value must be a relative path inside the manifest directory,
without `..` components or links escaping that directory. The matrix checks
every mapped file against `source_sha256` before execution and rechecks its
digest before numerical comparison. The paths and hashes appear in
`report.json` under `input_sha256`. This map only relocates training sources.
The phenotype, covariate, ordered FAM and prediction paths must remain
valid on the comparison machine.

Regenerate older public preparations before using strict mode. For externally
prepared cohorts, preserve an independent, ordered six-column FAM export and
record the same evidence at preparation time. A hand-written manifest with
paths alone remains useful for exploration.

Each strict one-to-one join saves `parity-decisions.tsv` beside the native
results, with full keys, both sample counts, signed effects, failure flags,
correction method and status, and significance decisions at both thresholds.
Rounded upstream values within half a printed unit of each significance
boundary are flagged in the table and in `significance_decisions`. The
exact threshold comparisons still apply. The table and summary use the same
float64 comparisons of stored `LOG10P` against each unrounded boundary.
Only finite values count as significant. Nonfinite values leave the decision
blank in the table. Mismatches count differences between the two sets of
significant results. Invalid statistics on successful tests still fail
validation.

Read the decision flags directly. A short decimal representation of a
float32 value in the TSV can obscure which side of a boundary it falls on.

When both outputs include `INFO`, the separate `info` diagnostic reports
finite-pair errors above 10⁻⁶ and the maximum difference. At each example
cutoff (0.8 and 0.9), `info.selection` counts every matched key once under
`both`, `upstream_only`, `native_only` or `neither`. Each side retains a key if
its own stored value is finite and at least the cutoff in float64. The
additional `upstream_at_cutoff` count identifies printed values exactly on
the boundary, where rounding could hide a difference from running REGENIE
with `--minINFO`. In strict mode the per-key flags are
`upstream_info_ge_0.8`, `native_info_ge_0.8` and the corresponding 0.9 columns.
If either input lacks `INFO`, the diagnostic is unavailable and these
columns are absent.

All rows still enter the original comparison. The
[two INFO definitions](../public/compatibility.md#variant-selection-and-info)
differ. For a filtered comparison, supply both tools with the same BGEN
prepared from a common list of variants. These diagnostics do not affect
acceptance or the five numerical bounds.

The report also records hashes of both output tables, the upstream log
and the paired score table when used. Keep all per-variant evidence inside
the approved workspace for restricted data.

### Checking variant sample counts

Equal cohort sizes can hide different denominators at individual variants.
`python -m tooling.benchmark.variant_counts` independently counts nonmissing
genotype calls in each quantitative trait's selected sample. See the
[worked command for four traits](all-of-us-chr22-pilot.md#check-n-for-every-variant-and-trait).
This is an optional post-run check. It leaves the runner, the paper matrix
and all numerical tolerances unchanged.

Use one completed native QT output root and one standard REGENIE BGEN
table per trait. For each `--reference TRAIT PREFIX_TRAIT.regenie` supply
`--ids TRAIT PREFIX_TRAIT.regenie.ids` from that same invocation. Use
`--ids-with-header` only for `--print-pheno` lists. Keep the original
names, paired files, command lines, logs and independently recorded hashes.
A count match cannot distinguish relabelled data with identical counts.

The check applies the `trait_samples` selection to the physical Oxford order.
It verifies each list of participants and the native ordered sample
fingerprint. Multiple traits require native per-phenotype inclusion. It
checks the native plan and Parquet integrity, the SAMPLE, phenotype and
covariate file digests, and the selected covariate names. A relocated
native manifest supplies only a comparable BGEN size. Pin the original
input digest with `--bgen-sha256` and check the original run provenance
independently. Embedded sample IDs are checked when present. Retain a
separate sample order check for files without those IDs.

Use biallelic diploid Layout 2 records in REF-first order. The reader checks
block structure, ploidy, phase and missing bits for each sample. The limits
are 64 MiB stored and 256 MiB expanded per block. The check reads both
phase encodings. Require compatibility with both engines separately before
running either one. The check does not decode probability values, compare
dosages, test the LOCO predictions or establish statistical equivalence.

All inputs must use the same literal, unique, physical site order and
unpadded autosomes 1 through 22. To change chromosome spelling, prepare a
new physical panel before association testing. Duplicate source keys are
tracked in a temporary SQLite database next to the requested output. Plan
for one copy of the keys on disk and one in-memory mask per trait. The
check streams each native table and reference independently, requiring
the standard header with INFO, an integer N and one ADD row per variant.

Only a complete match produces a private `summary.json` in a new directory.
It records input and native manifest hashes, selection fingerprints,
per-trait N ranges, counts of incomplete variants and total missing calls.
Each `ordered_keys_n_sha256` covers UTF-8 TSV with an LF after every line,
including the header `CHROM GENPOS ID ALLELE0 ALLELE1 N` with tab separators.
The site ID is the second BGEN identifier. A failure warrants investigation
with the original inputs retained. Preserve all previous parity failures
even if this additional check passes.

### Freezing a common variant panel

Choose the INFO definition, cutoff, reference sample and missingness rule
before testing. Save the selected keys and how they were obtained. For a
multi-trait comparison, decide whether to require eligibility in every
analysis sample. Report exclusions separately from significance changes on
shared sites. Filtering each result table independently can change the
denominator even when both commands specify the same cutoff.

#### Selecting by native dosage INFO before association

Use the following development tool when the predeclared rule uses
[g dosage INFO](../public/compatibility.md#variant-selection-and-info).
It takes the original REF-first Layout 2 BGEN, its Oxford SAMPLE and one
headerless, tab-separated FID and IID list per **distinct** sample set.
Supply a nonempty subsequence of the physical sample order. For example,
use the `.keep` files written by `tooling.workbench.trait_samples`. If
several traits have identical masks, pass that mask once. Equal numbers
of participants alone do not identify the same mask.

Build the trusted reader from this checkout. Use a new output directory
under a private writable parent. The selector runs the executable passed
to `--decoder` once per mask. The reader checks the full source without
a validation cache and computes observed N and INFO in chunks through the
native QT decoder. Each mask adds a validation and a decoding pass. Allow
space for the on-disk SQLite key index, the native BGEN index and the
sample axis in memory. No phenotype, LOCO file or association output
enters the calculation.

```bash
cargo build --release --locked -p g-genotype --example dosage_info
decoder="${CARGO_TARGET_DIR:-target}/release/examples/dosage_info"
uv run --no-sync python -m tooling.benchmark.dosage_panel \
  --decoder "$decoder" --bgen /analysis/source.bgen \
  --sample /analysis/source.sample --min-info 0.9 \
  --keep Y1 /analysis/Y1.keep --keep Y2 /analysis/Y2.keep \
  --out /analysis/eligibility
sha256sum /analysis/eligibility/selection.json
```

The rule keeps a site when its stored Float32 INFO, promoted without
rounding to binary64, meets the inclusive cutoff in every supplied set.
An undefined value excludes that site even at a zero cutoff. Each set
reports its undefined count separately. A single shared list can remove
sites passing in an individual sample. Quantify these exclusions by trait
and retain the unfiltered comparison. The example cutoff illustrates a
sensitivity analysis. It has no universal interpretation as imputation
quality.

The version 2 `selection.json` records both source digests, the reader
digest, sample counts, ordered sample fingerprints and the selection
histogram described below. Each `table_sha256` covers one headerless ASCII
stream in source order, with zero-based variant index, observed N and
`format(float(info), ".17g")` or `NA`, separated by tabs and terminated by
LF on every row. Site identity follows from that index in the pinned BGEN.
Pin the receipt and [build the physical panel](#binding-the-selection-to-a-physical-panel).
The check rejects a different Oxford SAMPLE even without embedded IDs.
Independently establish the original SAMPLE order against the source
genotypes. To claim agreement with a phenotype's analysis sample, compare
its `sample_set_fingerprint` to the native execution plan.

#### Selecting sites from several sample sets

Choose a quality measure and its sample sets before inspecting association
results. Export one **complete** TSV per sample set from the same unfiltered
source in the same allele orientation. Use the five key columns below
followed by `INFO`. Omit phenotypes, effect estimates and significance
columns. For example, the first two lines could be

```text
CHROM	GENPOS	ID	ALLELE0	ALLELE1	INFO
1	12345	rs1	A	C	0.8999999761581421
```

Write the stored value at full precision, for example with
`format(float(value), ".17g")`. Printing the example as `0.9` changes
whether it passes. Both the cutoff and each value must be decimal
proportions in [0, 1]. The comparison uses binary64 and includes equality.
Choose one list of participants and one table per distinct analysis sample.
Use unique labels made of ASCII letters, digits, dots, underscores or
hyphens. Run the selector under a private, writable parent with space for
the full SQLite key index.

```bash
uv run --no-sync python -m tooling.benchmark.info_panel \
  --bgen /analysis/source.bgen --min-info 0.9 \
  --quality Y1 /analysis/Y1.keep /analysis/Y1.tsv \
  --quality Y2 /analysis/Y2.keep /analysis/Y2.tsv \
  --out /analysis/eligibility
sha256sum /analysis/eligibility/selection.json
```

Supply `--quality LABEL SAMPLE_LIST TABLE` once per set. Each input must
be a distinct file. Lists must contain nonblank data. Check their actual
membership and the derivation of the INFO columns independently. The
selector records file hashes and cannot infer which samples were used
to compute an external column. Each table must contain every source
key exactly once, including sites failing another set. Table row order
is immaterial. The selector rejects mixed spellings of the same
chromosome, an empty intersection or disjoint retained chromosome blocks.

`selected.keys.tsv` contains the intersection in BGEN order.
`selection.json` records the cutoff, source identity, file digests,
per-set counts, selected key digest and a histogram. Bin `k` counts
variants passing in exactly `k` sample sets, starting at zero. Keep the
receipt hash independently. This external-table workflow writes a version 1
selection receipt and retains its original input checks.

#### Binding the selection to a physical panel

For either selection workflow, set `SELECTION_SHA256` to the recorded hash, then run

```bash
uv run --no-sync python -m tooling.benchmark.variant_panel \
  --bgen /analysis/source.bgen --sample /analysis/source.sample \
  --keys /analysis/eligibility/selected.keys.tsv \
  --selection-sha256 "$SELECTION_SHA256" --out /analysis/frozen
sha256sum /analysis/frozen/panel.json
```

This produces a version 3 panel receipt. It binds a copy of the adjacent
`selection.json` to the source BGEN digest and count, both ordered key
digests and the retained count. A different export with the same site
names fails this check. The matrix checks the copied decision again
alongside the panel. Retain the original tables and sample lists so a
reviewer can repeat the selection.

#### Freezing an existing list

For a prepared, REF-first Layout 2 BGEN, create a physical Step 2 subset
in a new directory under a private, writable parent.

```bash
uv run --no-sync python -m tooling.benchmark.variant_panel \
  --bgen /analysis/source.bgen --sample /analysis/source.sample \
  --keys /analysis/selected.tsv --out /analysis/frozen
sha256sum /analysis/frozen/panel.json
```

Use a UTF-8 TSV with one header and one row per requested key, in any order.

```text
CHROM	GENPOS	ID	ALLELE0	ALLELE1
1	12345	rs1	A	C
```

- Use canonical chromosomes 1 through 22, unsigned 32-bit decimal positions
  without leading zeros, the second BGEN identifier (RSID), and the first
  and second allele strings in their original case and order. The selector
  accepts BGEN labels 01 through 09 as 1 through 9 for matching and
  preserves the original records by default. The matrix compares literal
  labels and rejects zero-padded labels in a frozen panel before execution.
- Each source record must have two distinct alleles on an autosome.
  All retained records for one chromosome must form a single block.
  Missing tokens
  (`.`, `NA` and empty fields), whitespace, control characters, double quotes,
  alleles over 1 MiB and duplicate full keys anywhere in either input fail
  preparation. A repeated ID at a distinct key is allowed. All requested
  keys must exist. The selector performs no strand or allele conversion.
- Oxford SAMPLE must have the correct count and unambiguous identifiers.
  Embedded IDs, when present, must match in order throughout as either
  `FID_IID` or unique `IID`. Independently verify the original genotype
  pairing and REF orientation. A file without embedded IDs provides no
  internal evidence of sample order.
- Allow private scratch space for a disk-backed SQLite index of all source
  keys and requested keys alongside the new panel. The selector hashes
  the full input, checks record boundaries and copies complete records in
  source order. By default it changes only the header variant count and omits unselected
  records. Native genotype validation remains necessary. Preparation does
  not decode probabilities or apply INFO, MAC or association filters.

For a source with padded chromosome labels, pass
`--canonicalize-chromosomes` to `variant_panel`. This changes just the
two-byte chromosome token length and the token itself for selected
`01` through `09` records. The genotype blocks, IDs, positions, allele
strings and Oxford SAMPLE stay byte-identical. Inputs using two
spellings of one chromosome anywhere in the source fail this mode.
No other alias or result-table conversion is performed.

Without an INFO receipt, the default panel uses version 1 and this
explicit conversion uses version 2. With `--selection-sha256`, version 3
also supports conversion. Each converted panel records the source
spellings, targets, counts and SHA-256 of the original ordered selected
keys, including the five-column header and LF line endings. Even when
no changes are needed, the conversion records an empty list. The
matrix reconstructs this digest from the physical panel and mapping
and requires literal canonical keys.

Use `panel.bgen` and the unchanged `panel.sample` for both programs, without
a second INFO filter or a neighbouring `.bgi`. Retain the ordered
`panel.keys.tsv` and the completion receipt `panel.json` together. The
receipt binds the source and output BGEN, SAMPLE and both key lists by
SHA-256. Retain the source files and the original selection rule for audit.

In a new matrix manifest, set `bgen`, `sample`, `expected_variant_count` and
`chromosomes` for this subset. Set `variant_panel` to the receipt path and
`variant_panel_sha256` to its SHA-256. These two optional fields must occur
together. Freeze the panel before recording the Step 1 run so that the
existing provenance checks bind the correct test input. Keep the training
panel separate. Never edit an earlier Step 1 receipt to describe a new
test panel. For any panel, include the same `variant_panel`,
`variant_panel_sha256` and integer `expected_variant_count` in each
Step 1 entry's `inputs` and the manifest. Older preparations without
panel fields can still be used for their original inputs.

The matrix verifies the receipt, panel files, counts, physical sequence of
keys and chromosome blocks before execution. It rechecks input hashes and index absence before comparison
and matches each upstream result against the frozen full keys independent of
row order. Missing, extra or duplicate sites block comparison. The existing
comparison still tests native keys against the reference and applies the
original numerical criteria. Only a complete `--strict` run qualifies.
Keep all panels, keys, logs and receipts inside the authorized environment.

### Replaying the public 496-variant panel

Run this small example from the repository root with g installed in the
frozen development environment. Set `REGENIE` to the path of the official
REGENIE 4.1.3 executable and use new output directories. The last command
requires CUDA. Use all 500 people in the verified training FAM as the
reference sample. This reproduces the earlier 496-key selection from Y1
without running a preliminary association scan. Use an empty private
`results` directory.

```bash
set -euo pipefail
umask 077
mkdir results
cargo build --release --locked -p g-genotype --example dosage_info
decoder="${CARGO_TARGET_DIR:-target}/release/examples/dosage_info"
source=reference/regenie-patched/example/example_3chr
awk 'BEGIN {OFS="\t"} {print $1,$2}' "$source.fam" > results/all.keep
uv run --no-sync python -m tooling.benchmark.dosage_panel \
  --decoder "$decoder" --bgen "$source.bgen" --sample "$source.sample" \
  --min-info 0.9 --keep Y1 results/all.keep --out results/eligibility
echo "6865a1b5d693c09fd6aa8f5229ca58262267ff3233fcb6ed7fd792d35589e4aa  results/eligibility/selected.keys.tsv" | sha256sum -c
sha256sum results/eligibility/selection.json > results/selection.sha256
uv run --no-sync python -m tooling.benchmark.prepare_open \
  --regenie "$REGENIE" --variant-keys results/eligibility/selected.keys.tsv \
  --selection-sha256 "$(cut -c1-64 results/selection.sha256)" --out results/selected
sha256sum results/selected/inputs.json > results/inputs.sha256
uv run --no-sync python -m tooling.benchmark.paper_matrix \
  --inputs results/selected/inputs.json --regenie "$REGENIE" \
  --inputs-sha256 "$(cut -c1-64 results/inputs.sha256)" \
  --out results/comparison --strict
```

`prepare_open --variant-keys` accepts the five-column TSV described
above. In this complete public fixture, all 500 people in the verified
FAM participate in Y1. With `--selection-sha256`, preparation also
checks the adjacent `selection.json` and its copies during training.
Omitting this flag leaves the list unbound to a quality decision.
Preparation retains a copy of the requested keys, creates the physical
Step 2 panel, and trains both traits on the complete original BED,
BIM and FAM under `training/`. It rechecks the input hashes around each
training command and issues `inputs.json` only after both succeed.
The preparation also checks both sets of output paths against their
Step 1 prefixes and rejects shared output files before issuing the manifest.
Keep the training files and panel beside the manifest. Review
`results/comparison/report.json` for all three modes and both devices.

### Running on prepared cohorts

Run an exploratory comparison on an analysis-ready cohort.

```bash
uv run --no-sync python -m tooling.benchmark.paper_matrix \
  --inputs /analysis/inputs.json --out /analysis/attempt-01 \
  --regenie /tools/official/regenie --threads 4 --modes qt
```

Before launching Step 2, the matrix scans BGEN record boundaries and
chromosome labels even for a manifest without a panel receipt. Use autosomes
1 through 22 in contiguous blocks. A chromosome may occur in one block only.
In a local test with 500 records, an interleaved input made REGENIE 4.1.3
report block 4 of 3 and consume about 50 GiB before manual termination.
Do not retry such an input. Regenerate a grouped BGEN and its provenance.
This check runs outside the association timers.

The declared test chromosomes must match the actual chromosome blocks
in the BGEN, including for unfiltered inputs. When comparing with
REGENIE, use the original Step 1 LOCO layout. The first row after the
header must be nonempty. Each chromosome number must match its
physical row after the header. For example, chromosome 22 must be on
row 22, even when it is the only chromosome being tested. Blank lines
count towards that position. A file containing just a header and the
chromosome 22 row can be readable by g alone but fails this comparison.

The manifest requires `dataset`, `bgen`, `sample`, `covariates`, `covariate_columns`
(an array), `chromosomes` (an array of autosomes), and `expected_variant_count`.
Set `qt_phenotypes`, `qt_column`, and `qt_predictions` for QT and the equivalent
three `bt_` keys for either binary mode. Input paths in this JSON resolve relative
to its directory. Each prediction list contains the selected phenotype and the
absolute path to its upstream LOCO file. Use 1 for control, 2 for case, numeric
covariates, tab-delimited tables and a ref-first BGEN. Select variants with MAC
at least 0.5 within every requested complete-case sample before running. Preparation
checks this directly on the public fixture. For new data keep the variant-selection
record and report the final sample counts alongside the comparison.

`report.md` contains the process outcomes, timing and agreement. `report.json`
retains the commands, versions, hashes, hardware, sample counts and numerical
checks. Each timer covers a fresh process through output writes. Each native
cell uses its own empty JAX cache. The OS file cache is uncontrolled. A single
fixed-order run on this small dataset measures startup and does not establish
steady-state performance. `commands.sh` records processes that returned an exit code.
`planned-commands.sh` includes all requested cells, including skipped devices.
Reproduce the experiment with the matrix entry point and a fresh output directory.
`--plan-only` validates the inputs and records commands without running Step 2.

Keep the preparation manifest frozen. The matrix checks all requested traits
before timing any cell. It verifies the trait-specific LOCO digest even when
both selected columns are named `Y1`. New public preparations also bind the
Step 1 command history, prediction lists, input tables, BGEN and sample order
by file digest. A manual fixture without an expected LOCO hash is marked
unverified in `report.json`. A digest authenticates the bytes relative to the
manifest. The original pairing of samples and genotypes still needs an
independent provenance check.

### Quantitative discrepancy found by the public example

The [first run](https://github.com/kirilledition/g/actions/runs/46613016510/job/142522780370)
matched all 500 variant keys, allele frequencies within tolerance, and sample
counts. On the quantitative trait, 13 estimates changed sign and three variants
crossed p = 0.05. All three crossings were on chromosome 2
(`inf_57`, `inf_222`, `inf_372`). There were no crossings at 5 × 10⁻⁸.
Both binary modes passed, with 25 approximate-Firth corrections and zero failures.

On this trait the residual SD after covariate adjustment was 0.58565809.
The old quantitative path interpreted trained LOCO in raw phenotype units.
Upstream v4.1 fits LOCO on the standardized residual scale. It also retains
the full LOCO-adjusted residual norm for the null variance. Reconstructing
the upstream formula in float64 on the BGEN and the actual predictions
reproduced all 500 estimates to within 4.7 × 10⁻⁷ in β and 4.8 × 10⁻⁷
in SE. The original tolerances are retained.
