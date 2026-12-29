# Resume And Manifest

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | Step 2 resume and manifest behavior as of 2026-12-21 | Public user docs |

This page is the canonical user-facing reference for resumable output runs.

For output layout and schemas, see [Output Files](output-files.md). For config
merge behavior, see [Configuration](configuration.md).

## Per-Phenotype Metadata

Every phenotype output run writes:

```text
effective_config.toml
run_manifest.json
```

`effective_config.toml` is the final merged config after packaged defaults, the
optional TOML file, and explicit CLI overrides.

`run_manifest.json` records execution-plan-affecting state, including:

- manifest and output schema versions;
- association mode;
- BGEN, sample, phenotype, covariate, prediction-list, and selected LOCO
  prediction-file fingerprints;
- phenotype name, covariate names, sample count, variant count, and chunk size;
- multi-phenotype sample mode, phenotype compute-group identifier, sample-set
  fingerprint, covariate-design fingerprint, aligned phenotype-design
  fingerprint, and prediction-alignment fingerprint;
- selected association backend (`jax_dosage`, `jax_packed8` or `jax_mixed`) and
  resolved genotype delivery format;
- binary correction plan and binary kernel settings when applicable;
- quantitative variance thresholds when applicable;
- JAX device/precision policy and dtype choices;
- genotype-moment accumulation, covariate projection, and binary null-solver
  numerical policies;
- output writer settings;
- committed chunk identifiers and Parquet part metadata.

Pre-release manifest schema version `0` stores immutable compatibility state once under
`execution_plan`, with its SHA-256 digest in `execution_plan_hash`. Top-level
fields are limited to manifest/output schema versions and mutable lifecycle
metadata such as status, committed chunks, command, runtime, and interruption
state. The pre-release Parquet output schema is version `1` for quantitative
traits, `0` for binary score-only runs and `2` for binary runs with approximate
Firth. All three allow a null `INFO` when its
expected-variance denominator is undefined.

Initialization publishes the running status, command and runtime metadata
together after validating the execution plan. The effective configuration is
published next, before any writer starts. Each metadata file is written to
a new file in the same directory and renamed when ready. If configuration
publication fails, the running manifest can refer to an older configuration
or a missing file. A validated resume refreshes the descriptive fields and
writes the configuration again.

Reserve `run_manifest.json`, `run_manifest.json.tmp`, and
`effective_config.toml` for the writer. Profile mode also reserves `output_stage_timings.json`
and `output_stage_timings.json.tmp`. If present, these paths must be regular
files. Resume checks the reserved paths for every selected phenotype before
removing stale temporary files. Earlier runs could contain user-created
`effective_config.toml.tmp` backups. The writer leaves existing configuration
backups and abandoned temporary copies untouched and chooses the next free
name, such as `effective_config.toml.1.tmp`.

The manifest is the resume authority. It is intentionally stricter than a file
name check.

Sample identity is always the non-empty `(FID, IID)` pair, so there is no
identity-mode field in the execution plan. Sample-file fingerprints and aligned
sample-set fingerprints cover the concrete identity data used by the run.
Prediction-alignment fingerprints bind the LOCO headers and chromosome rows
seen during indexing plus the concrete per-trait sample-alignment recipe.

File fingerprints include resolved path, file size, and `mtime_ns`. Smaller
control files also include a SHA-256 content hash: sample, phenotype, covariate,
prediction-list, and LOCO prediction files referenced by the selected
phenotype or compute group. BGEN identity comes from the exact file opened by
the native reader and includes device, inode, size, modification time, and
change time. Keep the BGEN file unchanged between runs. A network
mount can expose different device identifiers on different compute nodes.
If the device identity differs, resume on the original node or start a
new output directory. The engine does
not hash the entire genotype file. On filesystems with coarse timestamps,
a same-size in-place edit can escape detection if the recorded timestamps
stay the same. Start a new run with a new input file after any such edit.

## Starting A New Run

Without `[output].resume = true`, `g` refuses to reuse a non-empty output run directory:

```text
Output run directory '<path>' already exists and is not empty. Enable [output].resume or choose a new output path.
```

Choose a new `--out` prefix, delete stale local output intentionally, or run
with `[output].resume = true` when the existing manifest belongs to the same planned run.

Planning a new or resumed run only inspects the selected output paths. `g` does
not create phenotype run directories until input preparation and validation of
every selected phenotype output have succeeded. Missing paths are treated as
absent. Other directory or manifest inspection errors stop planning.

For ordinary paths, each check resolves the nearest existing directory
and appends any missing suffix without creating it. A path containing
`..` is resolved component by component so that relative traversal follows
the target of an existing symbolic link. Dangling links and paths through
regular files are rejected. The engine rechecks the planned directories
before initializing output.

## Enabling Resume

```toml
[output]
resume = true
```

Resume is always strict: after manifest compatibility passes, `g` reconciles
committed chunk identifiers with the chunk files on disk before continuing.
There is no public resume-validation mode.

For a `jax_mixed` run, keep [mixed genotype delivery](configuration.md#mixed-genotype-delivery)
enabled on GPU. The reader checks compatibility using the full original chunk
plan, including committed chunks. This also applies when the only remaining
chunks require host decoding. Earlier `jax_dosage` and `jax_packed8` runs
retain their original format on resume.

If every chunk is already committed for every selected phenotype, the validated
resume completes without importing or configuring JAX, discovering devices, or
constructing an association backend. Input alignment, execution-plan and source
fingerprints, requested device policy, and every Parquet part still pass the
usual validation. Process-global logging, thread, and already configured JAX
policy compatibility checks also apply. A resume with pending chunks initializes
the requested backend and computes those chunks normally.

This reduces startup work for a completed resume. Fresh analyses and partial
resumes still initialize their compute runtime. Profile telemetry for a completed
resume has native preparation/execution timings and no JAX setup or backend
initialization stage.

This deferred initialization applies only when `resume = true`. Fresh analyses
initialize JAX before preparing output manifests, preserving the ability to fix a
device setup error and retry without an initialized output directory. During a
resume, an initialization failure aborts active writers while preserving existing
committed output; an interruption flushes writers and records its signal.

After the writers finish successfully, completion or interruption records new
chunk commits and the terminal status together in one atomic manifest update.
For each phenotype, `completed` requires exactly one commit for every planned
chunk. The plan covers every variant once, from zero to the declared variant
count. Recovered commits count toward this check. The writer rejects repeated
or off-plan deliveries before writing them. A missing chunk or a worker
failure prevents completion. An interrupted run may contain a subset of the
planned chunks.

When sending a chunk to a subset of traits, the writer accepts each
selected trait index once. It rejects duplicate or out-of-range indices
before submitting any rows from that batch. A caller can correct the
selection and retry the same chunk.

If the manifest update fails, the run reports an error. When new commits
exist, it also attempts to record those commits while retaining the previous
status and signal. This fallback does not count as successful completion.
Finalized Parquet parts remain available for strict resume reconciliation if
manifest persistence fails.

Every Parquet part must contain exactly one `g.output.chunk_commits` footer
entry and one `g.output.execution_plan_hash` entry matching the phenotype's
manifest. The same checks apply to parts recovered after a crash, even if
the manifest never recorded those commits. This prevents accidental reuse
of a sibling phenotype's part with identical chunk boundaries. The plan hash
identifies the analysis. It does not verify the contents of individual data
pages. Every part must use the current production Parquet schema, with unique
chunk identifiers and ranges matching the BGEN chunk plan.

Keep the original part filenames. Resume accepts only regular Parquet files
and checks each name against the footer filename and the first and last
chunk identifiers in write order. A symbolic link or an unexpected visible
file or directory under `parts/`, including a backup copy with a different
extension, can block resume. Move backups outside the dataset. Use a single
writer per run and leave the files unchanged until the process exits.

For a CPU run with `--minINFO`, the execution plan records the posterior
calculation policy, exact binary64 cutoff and scope. Joint mode also binds
the ordered sample union, including groups already completed on resume.
Changing the filter or its joint union requires a fresh output directory.
Only filtered parts also carry a single `g.output.info_filter_plan_hash`
footer entry matching the same execution plan hash. Each chunk
retains its original half-open BGEN range. Its `row_count` counts emitted
rows and can be zero. A fully filtered chunk is committed once. The sum of
retained counts must match the physical part. For an unfiltered run each
count must still equal the input span.

Part writes create hidden temporary files exclusively. An occupied staging
name blocks that write and preserves the existing file. Compatible resume removes recognized
stale temporary part files, including visible temporary files from older
writers, after all selected runs pass validation. An incompatible resume leaves
these files untouched along with the other output artifacts.

## Compatibility Checks

Resume first requires an existing pre-release schema-v0 `run_manifest.json`. It then
compares the current requested run against the canonical `execution_plan` and
its hash. A mismatch fails with a message naming the first incompatible
manifest field. Earlier manifest layouts are not adapted because the
application has no released legacy output contract.

Start a fresh output directory for any run created before
`execution_plan.output_writer.parquet_part_binding` was set to
`execution_plan_hash_v1`. This includes binary score-only runs. Matching
schema versions alone do not imply that resume is possible.

Incompatible resume attempts are non-mutating: `run_manifest.json` remains
unchanged and `effective_config.toml` is not newly created or overwritten until
all selected phenotype output runs pass compatibility checks.

After initialization, `run_manifest.json` must remain present for every
lifecycle update. If it is missing when an update begins, completion or
interruption fails instead of treating its absence as success or synthesizing
a replacement manifest.

Common mismatch causes:

- changed BGEN, sample, phenotype, covariate, prediction-list, or selected
  LOCO prediction file;
- changed sample, phenotype, covariate, prediction-list, or selected LOCO
  content even when path, size, and `mtime_ns` are preserved;
- changed phenotype or covariate columns;
- changed trait mode, binary correction plan, or Firth settings;
- changed `linear_minimum_variance` or `linear_relative_variance_tolerance`;
- changed selected association backend;
- changed multi-phenotype sample mode, aligned sample set, aligned phenotype or
  covariate design, or prediction alignment;
- changed chunk size or schema version;
- an application upgrade that changed fixed output-writer, result-dtype, or JAX
  policy recorded in the execution plan.

Resume is not a way to combine different analyses into one output directory.
Current manifests also fingerprint precise genotype moments, stable covariate
projection, and safeguarded binary null fitting. Runs created before these
policies were recorded require fresh output directories in both quantitative
and binary modes; their results cannot be mixed with current parts.

Quantitative output schema 1 requires binary64 association statistics in
the execution plan and all existing parts. The plan records
`score_dtype` and `result_statistic_dtype` as `float64`, the genotype
summary policy as `float64_moments_exact_constant_dosage_v2` and the linear
LOCO policy as `scaled_prediction_full_null_variance_v1`. The manifest format version is
independent of the output schema version. Version 0 quantitative output,
incompatible plans and old part schemas require a fresh run in another
directory. Leave completed files in the original directory unchanged.

The execution plan hash also covers the following entries in
`execution_plan.jax_policy`. Each applies only to its analysis mode.

| Analysis | Key | Required value | Computation |
| --- | --- | --- | --- |
| Quantitative on CPU | `linear_reduction_policy` | `independent_trait_reductions_v2` | The CPU reduction order is unchanged. |
| Quantitative on GPU | `linear_reduction_policy` | `independent_trait_reductions_cuda4_v3` | Fixed groups of four trait rows can change the order of FP64 additions. Start a fresh output directory for an older eight-row GPU run. |
| Quantitative | `linear_variance_policy` | `explicit_residual_constant_intercept_v3` | Explicit residuals preserve low bits near the cutoff. An intercept absorbs constant dosages exactly. |
| Quantitative | `linear_score_status_policy` | `invalid_score_failed_f64_v1` | The writer validates all four binary64 score statistics before assigning a status. |
| Quantitative | `linear_tail_policy` | `uniform_chisq_logtaileval_v2` | Short blocks use row contractions on CPU and fixed-height products on CUDA. The log normal tail uses order eight. |
| Binary with approximate Firth | `approximate_firth_sparse_dispatch_policy` | `exact_observed_mac_imputed_nonzeros_v2` | The observed MAC cutoff uses integer counts. The solver rechecks sparsity after imputation and orientation. |
| Binary with approximate Firth | `approximate_firth_projection_policy` | `weighted_residuals_float64_v1` | The weighted genotype projection computes residuals in float64. |
| Binary with approximate Firth | `approximate_firth_pseudo_iteration_policy` | `dense_cap_sparse_half_v1` | Sparse fits use half the total iterations. Only dense fits apply the additional pseudo-Firth cap. |
| Binary with approximate Firth and packed8 or mixed input | `binary_firth_packed8_policy` | `orient_numerator_before_float32_v1` | Packed rows select the allele before rounding the candidate dosage to float32. |

The last policy depends on the resolved format in
`execution_plan.association_backend.genotype_format`. A mixed plan can
deliver packed rows, even if no variant ultimately needs correction.
Quantitative, binary score-only and dosage-only Firth plans omit this key.
Workbench checks this distinction before publishing results.

Start a fresh run in a new output directory when a required policy is
missing or differs, even if the Parquet schema matches. This includes
quantitative runs with the v1 or v2 variance policy and approximate-Firth
runs with `revalidate_after_orientation_v1` or without the pseudo-Firth
iteration policy, including dosage-only runs. To finish an earlier run,
keep the original binary, configuration and inputs together.
Strict resume rejects incompatible plans before modifying any output.

Binary score-only runs retain schema 0 and can resume if the existing
compatibility checks pass. An approximate-Firth plan requires output
schema 2 with `score_dtype` set to `float32` and `result_statistic_dtype`
set to `float64`. Both binary modes record the genotype summary policy
`float64_moments_exact_constant_dosage_until_float32_boundary_v2`.

The new summary policies check exact equality for [dosage INFO](algorithm.md#matching-info-filters-on-probabilistic-genotypes).
Earlier `float64_moments_v1` and `float64_moments_until_float32_boundary_v1`
runs could report a small positive value for identical observed dosages.
Start a fresh run in a separate directory for either earlier policy.
This applies even to filtered runs because the manifest records the
genotype summary policy separately from `execution_plan.info_filter`.
The posterior calculation and the `--minINFO` cutoff are unchanged.

If a partial Firth run uses schema 0 or predates the float64 projection, restart
the entire run in a new output directory. Even if every completed chunk
used only score tests, the policy applies to the whole execution plan.
Resume rejects the old manifest before changing any files. The projection
policy leaves QT and binary score-only execution plan hashes unchanged.

Approximate-Firth manifests also identify the null solver's initial-convergence
policy. Runs created before valid initial convergence was accepted require a
new output directory. Binary score-only manifests omit this Firth-specific
marker but still require the current genotype and null-logistic policies above.

Approximate-Firth manifests fingerprint the fixed inner proposal policy as
`float32_elementwise_float64_reduction`. Older pre-release runs used the prior
all-`float64` inner policy and have a different execution plan and hash, so
they cannot be resumed into or mixed with current output parts.

In particular, runs whose execution plan still contains the removed
`firth_newton_raphson_zero_start_iterations` field have a different plan schema
and hash. Start a new output directory instead of resuming those pre-release
binary runs with a newer build.

The scalar approximate-Firth solver is the only supported correction path.
Pre-release configurations and manifests must remove the experimental
`use_block_firth_math` option and its block-only coefficient, likelihood,
step-halving, and initial-response settings. Effective configuration metadata
uses pre-release option schema version `0`, and these fields are not accepted
by pre-release manifest schema version `0`; start a new output directory
instead of resuming an older block-Firth-compatible run.

## Graceful Interruption

During `g regenie`, the first SIGINT or SIGTERM requests graceful shutdown. The
engine flushes queued chunks, saves committed output for resume, prints an
interruption message, and exits with `128 + signal_number` such as `130` for
SIGINT.

Interruptions raised while Python initializes a backend or executes a backend
callback retain their signal classification across the native boundary. If
output has been initialized, the same graceful flush and interruption metadata
path applies; an interrupted startup still returns the signal-derived status.

After that, rerun the same command with a config containing:

```toml
[output]
resume = true
```

## Parquet Parts And Resume

Committed Parquet parts are both the resumable unit and the completed dataset.
After interruption, resume writes only missing chunks and does not perform a
separate dataset consolidation step.
