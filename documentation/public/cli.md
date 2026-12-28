# CLI

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft; current Rust frontend CLI reference | main branch as of 2026-06-30 `g` and `g regenie` | Public user docs |

The Rust frontend owns CLI parsing for this branch. Use this page for behavior
and compatibility rules, then use live command help for the exact option list in
the checked-out commit:

```bash
uv run g --help
uv run g regenie --help
```

This experimental Rust CLI/config branch does not expose the previous
`g config init`, `g config validate`, or `g config explain` helper commands.

For statistical interpretation, see [Algorithm](algorithm.md). For TOML mapping
and merge behavior, see [Configuration](configuration.md).

## Command Grammar

```text
g [OPTIONS] COMMAND [ARGS]...
g regenie [--config PATH] [supported REGENIE-style options]
g batch --config PATH [--config PATH ...]
```

## Commands

| Command | Purpose |
| --- | --- |
| `g regenie` | Run a REGENIE-compatible Step 2 association scan. |
| `g batch` | Run complete configurations sequentially while reusing one process. |

## Batch Runs

Use `g batch` for compatible scans that would otherwise start separate Python
and JAX processes:

```bash
uv run g batch \
  --config chromosome_21.toml \
  --config chromosome_22.toml
```

Each path must contain a complete configuration, including its input and output
paths. Batch mode does not accept per-run CLI overrides. Before starting the
first scan, `g` constructs every frontend config, rejects equal or nested output
run roots including aliases through existing symlink ancestors and paths with
`..` after a symlink, and verifies that process-global logging, native thread,
device, and JAX cache policies are
compatible. Missing output-directory suffixes are allowed; dangling symlinks
and paths that traverse a regular file fail validation. Input files, sample
and prediction compatibility, existing output
state, and resume manifests are checked by each entry's engine preflight when
that entry starts.

Runs execute in argument order. The batch stops on the first runtime failure or
interruption; outputs completed by earlier entries remain valid, and later
entries are not started.

## Required Scan Inputs

The packaged defaults supply runtime defaults, but a real Step 2 run still
requires these run-specific inputs:

| Option | Required when | Meaning |
| --- | --- | --- |
| `--bgen PATH` | Always | BGEN genotype source. |
| `--phenoFile PATH` | Always | Phenotype table. |
| Repeated `--phenoCol NAME` | Always | One or more phenotype columns. |
| `--pred PATH` | Always | Upstream REGENIE Step 1 prediction list. |
| `--out PATH` | Always | User output prefix. |
| `--sample PATH` | Always | Oxford sample file providing BGEN row identities. |
| `--covarFile PATH`, repeated `--covarCol NAME` | When the model uses covariates | Covariate table and selected columns. |

## Supported REGENIE-Style Options

| Option | TOML section | Meaning |
| --- | --- | --- |
| `--qt` | `[trait]` | Quantitative trait mode. |
| `--bt` | `[trait]` | Binary trait mode. |
| `--bgen` | `[input]` | BGEN genotype file. |
| `--sample` | `[input]` | Required Oxford sample file; embedded BGEN sample identifiers are unsupported. |
| `--phenoFile` | `[input]` | Phenotype table. |
| `--phenoCol` | `[input]` | Repeatable phenotype column option. |
| `--covarFile` | `[input]` | Covariate table. |
| `--covarCol` | `[input]` | Repeatable covariate column option. |
| `--pred` | `[input]` | REGENIE Step 1 prediction list. |
| `--minINFO` | `[input]` | Minimum posterior INFO for CPU scans, inclusive. |
| `--info-scope` | `[input]` | G-specific choice of `joint` or `per-phenotype` for the INFO filter. |
| `--bsize` | `[trait]` | Variants per processing block. |
| `--out` | `[output]` | Output prefix. |
| `--binary-fallback` | `[binary]` | `score_only` or `firth_approximate`. |
| `--pThresh` | `[binary]` | Score-test p-value threshold for approximate Firth candidates. Requires `--binary-fallback firth_approximate`. |
| `--firth-se` | `[binary]` | Firth-derived standard error reporting for corrected rows. |

## Posterior INFO filtering on CPU

For a complete configuration with `[compute] device = "cpu"`, use
`--minINFO` to filter unphased diploid BGEN variants. For example, these
commands apply the same threshold to different sample sets.

```bash
g regenie --config analysis.toml --minINFO 0.8 --out results/joint
g regenie --config analysis.toml --minINFO 0.8 --info-scope per-phenotype --out results/separate
```

- `--minINFO` accepts a finite number from 0 through 1 inclusive. Omit it
  to keep every row and report the original dosage-based INFO. Explicit
  zero enables the posterior calculation and can still exclude negative
  or undefined values.
- `--info-scope joint` is the default when a threshold is supplied.
  Each variant must pass on the union of the aligned samples and on
  the target phenotype's own samples. This matches the two INFO checks
  in joint REGENIE BGEN scans.
- `--info-scope per-phenotype` tests the target samples alone. Choose this
  for comparisons to separate single-phenotype REGENIE runs. The scope
  setting requires a cutoff. It does not change the association sample or
  override complete-case analysis.

Use the same ordered BGEN input and reference allele convention. G uses
the first allele as reference. See [INFO calculation](algorithm.md#matching-info-filters-on-probabilistic-genotypes)
for limitations at the boundary.

## Supported Modes

Quantitative Step 2:

```bash
uv run g regenie \
  --qt \
  --bgen /path/to/genotypes.bgen \
  --sample /path/to/genotypes.sample \
  --phenoFile /path/to/phenotypes.tsv \
  --phenoCol phenotype_continuous \
  --covarFile /path/to/covariates.tsv \
  --covarCol age --covarCol sex \
  --pred /path/to/regenie_step1_qt_pred.list \
  --out /path/to/output/g_quantitative_regenie2
```

Binary score test:

```bash
uv run g regenie \
  --bt \
  --bgen /path/to/genotypes.bgen \
  --sample /path/to/genotypes.sample \
  --phenoFile /path/to/phenotypes.tsv \
  --phenoCol phenotype_binary \
  --covarFile /path/to/covariates.tsv \
  --covarCol age --covarCol sex \
  --pred /path/to/regenie_step1_pred.list \
  --out /path/to/output/g_binary_score_regenie2
```

Binary approximate Firth fallback:

```bash
uv run g regenie \
  --bt \
  --bgen /path/to/genotypes.bgen \
  --sample /path/to/genotypes.sample \
  --phenoFile /path/to/phenotypes.tsv \
  --phenoCol phenotype_binary \
  --covarFile /path/to/covariates.tsv \
  --covarCol age --covarCol sex \
  --pred /path/to/regenie_step1_pred.list \
  --binary-fallback firth_approximate \
  --pThresh 0.01 \
  --out /path/to/output/g_binary_firth_regenie2
```

## Boolean Override Semantics

Boolean CLI options use positive REGENIE-compatible flags:

```text
--qt
--bt
--firth-se
```

Only flags explicitly present on the command line override the TOML config.
Omitting a boolean flag leaves the value from `--config` or packaged defaults
unchanged. Set canonical TOML fields to `false` when disabling a shared or
packaged setting.

Trait flags have additional rules:

- `--qt` and `--bt` are mutually exclusive when enabled in the same layer.
- An explicit `--qt` selection clears binary mode for the merged config.
- An explicit `--bt` selection clears quantitative mode for the merged config.
- If neither mode is explicitly set by the user, the packaged default applies.

Binary-only options (`--binary-fallback`, `--pThresh`, `--firth-se`) are rejected
for quantitative runs. For binary score-only runs, omit `--pThresh` and
`--firth-se`. An explicit threshold cannot enable approximate Firth on its own.
Exact Firth is not part of the option surface.

## Runtime Options

The command line intentionally exposes only `--config` and supported REGENIE
Step 2 flags. Native device, scheduling, BGEN policy, numerical, JAX, writer,
resume, and diagnostics settings use canonical snake_case TOML fields. This
keeps a REGENIE-compatible CLI without duplicating the full native config
surface as command-line aliases.

| TOML setting | Meaning |
| --- | --- |
| `[compute].cpu_threads` | Optional native Rayon worker count; when omitted, Rayon selects the CPU count. |

Logging sinks, native thread policy, and JAX runtime settings are process-global
inside one Python process. Separate `g regenie` invocations are isolated by
their process. `g batch` verifies these policies across every requested run
before starting work. Once a JAX configuration attempt begins, a configuration
update or device validation failure requires a fresh process because JAX may
already be partially configured. After successful setup, a diagnostic failure
leaves the configured runtime usable. Cache-directory creation occurs before that transition,
so a directory-creation failure remains retryable. Device and the optional
`[compute].jax_cache_dir` participate in batch compatibility; precision,
persistent-cache thresholds, auxiliary caches, and transfer guards are fixed
implementation policy rather than TOML settings.

## Unsupported Options

`uv run g regenie --help` is the authoritative list of supported flags on this
experimental Rust frontend branch. Familiar REGENIE flags that are absent from
help are not accepted yet.

Common absent flags include `--bed`, `--pgen`, `--keep`, `--remove`,
`--extract`, `--exclude`, `--catCovarList`, `--test`, `--t2e`, and `--spa`.

For the supported compatibility surface, see [Compatibility](compatibility.md).

## Exit And Usage Expectations

| Situation | Expected result |
| --- | --- |
| `g --help`, `g regenie --help`, `g batch --help` | Exit `0` and print help. |
| Missing command, invalid option, invalid value, or validation error | Non-zero usage/error exit; invalid root usage exits `2`. |
| Successful `g regenie` run | Exit `0` and print generated artifact paths. |
| Successful `g batch` run | Exit `0` after every config completes and print each run's artifact paths in order. |
| Batch-wide config, output-root, or process-policy failure | Exit before creating output for any batch entry. |
| Per-entry preflight or runtime failure during `g batch` | Stop at the failing entry, preserve earlier completed outputs, and do not start later entries. |
| Runtime failure during `g regenie` | Exit `1` and print a concise `Error: ...` line without a Python traceback. Configured logs and telemetry contain structured failure details. |
| First SIGINT or SIGTERM during `g regenie` | Flush queued chunks for resume, print an interruption message, and exit with `128 + signal_number` such as `130` for SIGINT. If flushing data or manifests fails, report the cause and exit with code `1`. |
| Signal first observed after saving all output | Keep the paths and report a warning. A completed final entry retains exit code `0`. If batch entries remain, stop before the next one with code `130` for SIGINT or `143` for SIGTERM. |
| Timing, telemetry close or logging close failure after saving output | Print the saved paths, report the error and exit `1`. Check the completed manifests before deciding to retry. A prior failure or interruption keeps its original exit code and message. |
| Second SIGTERM during graceful drain | Terminate immediately with the operating system's default SIGTERM action. |

Run outputs and resume metadata are documented in [Output Files](output-files.md)
and [Resume and Manifest](resume-and-manifest.md).
