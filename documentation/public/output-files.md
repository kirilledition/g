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

Binary runs use `.regenie2_binary.run`. Unsafe characters in phenotype names are
replaced with underscores and long names are truncated in directory slugs.

`[output].output_run_directory` overrides the default `<out>.g` run root.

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
the format's delta fallbacks where applicable. Floating-point result columns
use `BYTE_STREAM_SPLIT` before Zstandard compression. Check the logical
schema in each run manifest before loading or combining output parts.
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
Keep filenames unchanged and store backups outside `parts/`.

With [mixed genotype delivery](configuration.md#mixed-genotype-delivery),
`execution_plan.association_backend.genotype_format` in the manifest is
`mixed`. Host-decoded and GPU-decoded chunks share the same Parquet dataset,
column types and chunk numbering.
In-progress part files use hidden temporary names, so the directory reader
above excludes them. After every selected run passes resume compatibility,
recognized stale temporary part files are removed before writing resumes.

## Result Schema

### Rows under a posterior INFO filter

For [filtered CPU runs](cli.md#posterior-info-filtering-on-cpu) a part can
have fewer rows than its input span, including zero. Variant order and
allele order are retained. Adjacent chunks can lose different numbers of
variants, so join outputs by variant keys, never by ordinal row number.
Use the manifest's `execution_plan.info_filter` to identify the INFO
definition and selection rule. Only filtered parts also carry
`g.output.info_filter_plan_hash`, which must match the same execution plan
hash. The physical `INFO` column remains `Float32`.

### Current pre-release schemas

The execution plan determines **by mode** in the column table below.

| Analysis | Output schema version | Association columns |
| --- | --- | --- |
| Binary score only | 0 | `Float32` |
| Quantitative | 1 | `Float64` |
| Binary with approximate Firth | 2 | `Float64` |

All chunks within a run use the same type, including invalid statistics
stored as NaN and chunks without Firth candidates. When reading legacy
binary parts, check the manifest before combining files. Version 0 Firth
parts have already lost precision. Casting them cannot recover it.

| Column | Parquet type | Nullable | Unit | Meaning |
| --- | --- | --- | --- | --- |
| `CHROM` | `Utf8` | No | - | Variant chromosome label. |
| `GENPOS` | `Int64` | No | base-pair index | Variant position. |
| `ID` | `Utf8` | No | - | Variant identifier. |
| `ALLELE0` | `Utf8` | No | - | Reference/first allele string. |
| `ALLELE1` | `Utf8` | No | - | Alternate/second allele string. |
| `A1FREQ` | `Float32` | No | allele frequency | Observed allele-one frequency after sample alignment. |
| `INFO` | `Float32` | Yes | INFO score | Default dosage INFO is zero for identical observed dosages with positive expected variance and null for no calls or zero expected variance. With `--minINFO`, posterior INFO on the phenotype samples after filtering. |
| `N` | `Int32` | No | sample count | Number of observed genotypes used in statistics. |
| `BETA` | by mode | No | effect size | Estimated effect for `ALLELE1`. |
| `SE` | by mode | No | effect size standard error | Standard error for `BETA`. |
| `CHISQ` | by mode | No | chi-squared statistic | Score statistic or equivalent Step 2 metric. |
| `LOG10P` | by mode | No | -log10(p) | Association significance. |
| `CORRECTION_METHOD` | `Utf8` | No | - | Diagnostic correction method label. |
| `CORRECTION_STATUS` | `Utf8` | No | - | Diagnostic correction status label. |

The schema applies to both association modes: `regenie2_linear` and
`regenie2_binary`.

Current correction method/status pairs are:

| `CORRECTION_METHOD` | `CORRECTION_STATUS` | Meaning |
| --- | --- | --- |
| `score` | `success` | Score-test row with no fallback correction applied. |
| `score` | `failed` | Score test did not produce a valid statistic, so no fallback candidate was selected. |
| `firth_approximate` | `success` | Successful approximate-Firth fallback row. |
| `firth_approximate` | `failed` | Approximate-Firth fallback failed. |

For quantitative rows, `score` requires four finite statistics, a positive
standard error, and nonnegative `CHISQ` and `LOG10P` for success.
A failed row keeps any finite effect estimate and stores the other three
statistics as `NaN`. A nonfinite effect estimate is also stored as `NaN`.
This includes monomorphic variants that remain after input filtering.

The `firth_approximate` label describes the current experimental correction
diagnostic path. It does not imply exact Firth support. SPA correction labels
are reserved for future support and are not emitted by current runs.

Current schema properties:

- The manifest records the version above in `output_schema_version`.
- Column order is part of the contract for stable downstream parsing.
- Invalid association statistics are stored as `NaN`. Undefined `INFO` values
  use Arrow nulls because the genotype has no valid expected-variance denominator.
- `A1FREQ` and `INFO` remain `Float32` for both modes.

Compatibility policy:

- New columns may only be appended and must be documented.
- To migrate a quantitative run from version 0, rerun it in a new output
  directory. Widening old columns cannot recover the lost input precision
  or update the LOCO adjustment. Existing parts remain readable with their
  original schema.
- After the first release, changing an existing column name, type,
  nullability, order, or semantics requires an output schema version bump.
- Additional correction labels or diagnostic meanings require a documented
  schema policy change before release.

Consumers should check both the manifest and the physical types of all
four association fields. Keep QT values in binary64 through comparisons,
including on a final short block or a resumed run.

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

Successful CLI runs print each phenotype run directory and its `parts/`
Parquet dataset directory. If all manifests completed but an output timing
report failed, the CLI still prints those paths and exits with code 1.
A timing error during an otherwise successful interruption leaves the
signal exit code intact.

At completion or interruption each phenotype flushes its accepted chunks,
even if another phenotype fails. A data or manifest failure takes priority
over a timing failure. Inspect the individual manifests before resuming.
A finished part can be recovered during validated resume even if the
corresponding manifest update failed.
