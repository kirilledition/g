# Output Files

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | main branch as of 2026-07-10 output file contracts | Public user docs |

This page is the canonical user-facing output contract for `g regenie`.

For resume validation, see [Resume and Manifest](resume-and-manifest.md). For
the interpretation of result fields, see [Algorithm](algorithm.md#reading-output-rows).

## Output Root

`--out` is an output prefix, not a single output file. By default, `g` creates a
run root next to that prefix:

```text
<out>.g/
```

Each phenotype gets a deterministic directory:

```text
<out>.g/
  trait_0001_<phenotype>.regenie2_linear.run/
  trait_0002_<phenotype>.regenie2_linear.run/
```

Binary runs use `.regenie2_binary.run`. The engine replaces unsafe characters
with underscores and truncates the phenotype slug to 80 characters before
appending the model suffix. A phenotype called `x.run` therefore produces
`trait_0001_x.run.regenie2_linear.run/` for QT and
`trait_0001_x.run.regenie2_binary.run/` for BT when listed first. Older
builds could omit the model suffix for slugs ending in `.run`. Start a fresh
scan if an older output directory lacks this suffix.

`[output].output_run_directory` overrides the default `<out>.g` run root,
even with an explicit `--out` on the command line. The prefix is still
required. Omit `output_run_directory` to choose the root using `--out`.

Before creating output metadata, `g` resolves existing symlinks and rejects
equal or nested physical output locations across phenotypes, including their
`parts/` directories. Distinct path spellings cannot be used to share writable
result directories. Dangling symlinks and paths through regular files fail
validation.
The resolved absolute run and parts paths are retained for subsequent
inspection and writing, and reported artifact paths use these destinations.

## Parquet Dataset Layout

Parquet parts are the only result format and the completed dataset. No
single-file consolidation is required. A typical completed run writes:

```text
results/example.g/
  logs/
    events.jsonl
  trait_0001_phenotype_continuous.regenie2_linear.run/
    parts/
      part_000000000_000000007.parquet
      part_000000008_000000015.parquet
      part_000000016_000000023.parquet
      part_000000024_000000031.parquet
    effective_config.toml
    run_manifest.json
```

The first and last identifiers in a part name are zero-padded engine chunk
identifiers. A file contains one or more consecutive chunks according to the
internal output grouping policy. A single-chunk file uses
`part_<chunk>.parquet`; a grouped file uses `part_<first>_<last>.parquet`.
Chunk grouping and Parquet compression are internal policies, not public
configuration keys.

Current parts use Parquet format version 2.0. Integer and string columns use
the format's delta fallbacks where applicable. Both `Float32` and `Float64`
columns use `BYTE_STREAM_SPLIT` before Zstandard compression. The pre-release
output schema version remains `0`.
Supported Python readers are PyArrow `>=24.0.0` and Polars `>=1.41.2`, matching
the project's dependency floors. Older readers must support Parquet 2.0 and
`BYTE_STREAM_SPLIT` or be upgraded before consuming current parts.

Read `parts/` directly as a Parquet dataset. For example:

```python
import pyarrow.dataset as dataset

results = dataset.dataset(
    "results/example.g/trait_0001_phenotype_continuous.regenie2_linear.run/parts",
    format="parquet",
)
table = results.to_table()
```

Part files are committed atomically. Each Parquet footer carries
`g.output.chunk_commits` and `g.output.execution_plan_hash`. The latter must
match the execution plan hash in the corresponding phenotype manifest.
The manifest's `part_sha256` object maps each final filename to the SHA-256
of the entire file, including the footer. The writer checks the staged file
against the bytes it wrote before publishing it. Keep the hidden
`.<filename>.sha256` receipts with the parts for recovery if a process exits
between the rename and the manifest update. These checks detect accidental
changes and do not authenticate the source of a dataset.
Keep filenames unchanged and store backups outside `parts/`.
In-progress part files use hidden temporary names, so the directory reader
above excludes them. After every selected run passes resume compatibility,
recognized stale temporary part files are removed before writing resumes.

## Result Schema

### Current Pre-Release Schema Contract (v0)

| Column | Parquet type | Nullable | Unit | Meaning |
| --- | --- | --- | --- | --- |
| `CHROM` | `Utf8` | No | - | Variant chromosome label. |
| `GENPOS` | `Int64` | No | base-pair index | Variant position. |
| `ID` | `Utf8` | No | - | Variant identifier. |
| `ALLELE0` | `Utf8` | No | - | Reference/first allele string. |
| `ALLELE1` | `Utf8` | No | - | Alternate/second allele string. |
| `A1FREQ` | `Float32` | No | allele frequency | Observed allele-one frequency after sample alignment. |
| `INFO` | `Float32` | Yes | INFO score | Observed dosage variance ratio. Zero for a constant observed dosage with positive expected variance. Null with no calls or zero expected Hardy-Weinberg variance. See [differences from REGENIE](compatibility.md#variant-selection-and-info) before filtering. |
| `N` | `Int32` | No | sample count | Number of observed genotypes used in statistics. |
| `BETA` | `Float32` | No | effect size | Estimated effect for `ALLELE1`. |
| `SE` | `Float32` | No | effect size standard error | Standard error for `BETA`. |
| `CHISQ` | `Float64` | No | chi-squared statistic | Score statistic or equivalent Step 2 metric. |
| `LOG10P` | `Float64` | No | -log10(p) | Association significance. |
| `CORRECTION_METHOD` | `Utf8` | No | - | Diagnostic correction method label. |
| `CORRECTION_STATUS` | `Utf8` | No | - | Diagnostic correction status label. |

QT, binary score and approximate Firth use double precision for the two
test statistics on both devices, for dosage and packed8 inputs. Apply a
strict p-value cutoff to successful rows with finite `LOG10P`. For example,
select results in Polars using the following filter.

```python
import math

import polars as pl

threshold = 5e-8
significant = (
    (pl.col("CORRECTION_STATUS") == "success")
    & pl.col("LOG10P").is_finite()
    & (pl.col("LOG10P") > pl.lit(-math.log10(threshold), dtype=pl.Float64))
)
```

Rounding `LOG10P` to single precision can merge values on opposite sides
of a cutoff. Reconstructing `CHISQ` from the rounded `BETA` and `SE` can
also change the result.

### Comparing results across tools

Read `CHROM` as text. For example, a BGEN label of `01` can appear as
`01` in g and `1` in REGENIE. A literal key comparison will fail. Inspect
the input labels and resolve any aliases before generating a shared input.
Check for collisions on the full variant key and keep the original labels
in your audit record.

`INFO` measures observed dosage variation in g. A program using posterior
genotype probabilities can report a different value even when the association
results agree. Applying the same `INFO` cutoff independently can select
different variants. For comparisons, select a common variant list once and
verify the keys and allele order in both outputs.

### Correction methods and status

| `CORRECTION_METHOD` | `CORRECTION_STATUS` | Meaning |
| --- | --- | --- |
| `score` | `success` | Score-test row with no fallback correction applied. |
| `score` | `failed` | Score test did not produce a valid statistic. |
| `firth_approximate` | `success` | Successful approximate-Firth fallback row. |
| `firth_approximate` | `failed` | Approximate-Firth fallback failed. |

Quantitative runs report `score` for every trait and variant. A constant dosage
with an intercept, insufficient residual genotype variance, zero residual
phenotype variance after LOCO adjustment, or numerical overflow gives
`failed`. These rows retain their variant metadata and have `NaN` in `SE`,
`CHISQ` and `LOG10P`. A finite `BETA` alone does not establish a valid test.
Filter on `CORRECTION_STATUS = 'success'` before interpreting associations.
A valid zero score has `CHISQ = 0`, `LOG10P = 0` and status `success`.

Binary rows with status `failed` have `NaN` in all four statistics. For
a Firth run, use the method label to identify attempted corrections,
including failures. Use a separate [score-only run](algorithm.md#binary-approximate-firth-fallback)
to check the original decision.

The `firth_approximate` label describes the current experimental correction
diagnostic path. It does not imply exact Firth support. SPA correction labels
are reserved for future support and are not emitted by current runs.

Current schema properties:

- `output_schema_version`: `0`
- Column order is part of the contract for stable downstream parsing.
- Invalid association statistics are stored as `NaN`. Undefined `INFO` values
  use Arrow nulls because the genotype has no valid expected-variance denominator.
- `A1FREQ`, `INFO`, `BETA` and `SE` use `Float32` in both modes.
- `CHISQ` and `LOG10P` use `Float64` in both modes. All
  parts within a run must have the same ordered schema.

Compatibility policy:

- New columns may only be appended and must be documented.
- Before the first release, the contract version remains `0`; incompatible
  pre-release output is rejected through strict manifest and Parquet-schema
  validation rather than implying a stable numbered migration path.
- After the first release, changing an existing column name, type,
  nullability, order, or semantics requires an output schema version bump.
- Additional correction labels or diagnostic meanings require a documented
  schema policy change before release.

Earlier pre-release QT and BT parts used `Float32` for all four statistics.
Read those datasets separately. Widening an old column cannot recover lost
digits or change the selected corrections. Rerun those analyses in a new directory with
`resume = false`. See [Resume and Manifest](resume-and-manifest.md) for the
fields that identify the format.

## Telemetry And Logs

When telemetry is enabled, run-level logs default under:

```text
<out>.g/logs/
```

Common files:

| File | Written when | Meaning |
| --- | --- | --- |
| `events.jsonl` | Progress or profile telemetry is enabled | Lifecycle and profile events. |
| `profile.summary.json` | Profile telemetry is enabled | Aggregate native stage summary. |
| `output_stage_timings.json` | Profile telemetry is enabled | Per-phenotype output writer timings. |

Diagnostics paths are derived from the output run directory; the production
frontend currently exposes only `[diagnostics].telemetry`.

### Execution summary

A completed invocation emits `association_execution_summary` in
`events.jsonl`. With telemetry off, the same fields appear in an info-level
diagnostic on stderr. This event describes the current invocation, including
partial resumes, independently of the original run manifest.

| Field | Meaning |
| --- | --- |
| `requested_device`, `jax_platform` | Requested CPU or GPU and the observed default platform (`cpu`, `cuda`, or `none` when no backend was initialized). |
| `genotype_format`, `decoder` | Resolved `dosage` or `packed8` representation and actual decoder (`host`, `nvcomp`, `mixed` or `none`). GPU association can use host decoding. |
| `decoder_fallback_reason` | GPU runs using host decoding report `dosage_required`, `non_zlib_compression` or `backend_host_only`. Otherwise null. |
| `processed_chunk_count` | Completed group-by-chunk computations. A complete resume with zero new work reports zero. Exclude it from throughput measurements. |
| `host_decode_count`, `nvcomp_decode_count`, `shared_source_decode_count` | Host decodes, direct device decodes and shared device decodes. A shared decode serves two group computations and counts once. |
| `firth_components`, `firth_fallback_reason` | Selected implementation (`jax`, `cuda`, `not_applicable`) and a reason code for an unavailable CUDA runtime, incompatible device or failed optional FFI registration, otherwise null. |
| `firth_candidate_count` | Candidate lanes computed across the group, including traits calculated before filtering out previously committed outputs during resume. |

The selected implementation can have zero candidates. Use a CUDA trace to
verify actual kernel launches and their duration. The summary adds no
device-to-host synchronization.

Successful CLI runs print each phenotype run directory and its `parts/`
Parquet dataset directory.
