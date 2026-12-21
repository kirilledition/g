# Resume And Manifest

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | Step 2 resume and manifest behavior as of 2026-12-19 | Public user docs |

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
- selected association backend such as `jax_dosage` or `jax_packed8`, with the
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
state. The pre-release Parquet output schema is version `0`; it makes `INFO` nullable when
its expected-variance denominator is undefined.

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
change time. This rejects replacement or in-place mutation without hashing the
large genotype file during normal startup.

## Starting A New Run

Without `[output].resume = true`, `g` refuses to reuse a non-empty output run directory:

```text
Output run directory '<path>' already exists and is not empty. Enable [output].resume or choose a new output path.
```

For a fresh scan, choose a new `--out` prefix. If the config specifies
`[output].output_run_directory`, change that directory or remove the setting
because it takes precedence over the prefix. Use `[output].resume = true`
only when every selected phenotype already has a compatible manifest.

Planning a new or resumed run only inspects the selected output paths. `g` does
not create phenotype run directories until input preparation and validation of
every selected phenotype output have succeeded. Missing paths are treated as
absent; other directory or manifest inspection errors stop planning.

## Coordinating Writers

Give each run exclusive use of its run directory and its physical `parts`
directory. This includes targets of symbolic links. Serialize overlapping
jobs and retries in your scheduler, including jobs on different nodes.
Before resuming, confirm that the previous process has exited. Keep the
directories and links unchanged throughout a run.

On Linux, each writer requests a nonblocking exclusive advisory lock on every
selected run directory and every existing `parts` directory before inspecting
recoverable parts or removing staging files. This protects a live writer even
if a second run has a different manifest and points to the same parts. For a
valid empty resume, a missing `parts` directory is created and locked after
validation. Fresh runs also lock newly created parts directories. An
unavailable lock stops initialization. Locks are released when the run ends
or its process exits. Other platforms and processes that ignore advisory
locks are outside this check.

The file system must enforce the same lock across all participating clients.
In a two-node BeeGFS test, both clients acquired an exclusive lock on the
same directory at once. Keep scheduler-level serialization across nodes
even when locking works locally.

Serialization prevents overlapping writes. Resume also checks the identity
of the input files. On a shared filesystem, two clients can report different
file-system device numbers for the same BGEN path and inode. A mismatch in
`execution_plan.bgen.device` stops resume even if the file contents agree.
Retry on the original node with the original mount and unchanged inputs.
If that identity is unavailable, start a new run in a fresh directory. Keep
the old manifest and committed parts intact.

In a single-node BeeGFS test before this guard was added, two processes
resumed the same interrupted run.
Both reported success and computed the same two pending chunks. The process
that finished last replaced the other process's Parquet part. The bytes
matched in this test. A successful exit or a matching digest does not
establish exclusive access.

## Enabling Resume

```toml
[output]
resume = true
```

Resume is always strict: after manifest compatibility passes, `g` reconciles
committed chunk identifiers with the chunk files on disk before continuing.
There is no public resume-validation mode.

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

If that update fails, the run reports an error. When new commits exist, it also
attempts to record those commits while retaining the previous status and signal.
This fallback does not count as successful completion. Finalized Parquet parts
remain available for strict resume reconciliation if manifest persistence fails.

Every Parquet part must contain exactly one `g.output.chunk_commits` footer
entry and one `g.output.execution_plan_hash` entry matching the phenotype's
manifest. The same checks apply to parts recovered after a crash, even if
the manifest never recorded those commits. This prevents accidental reuse
of a sibling phenotype's part with identical chunk boundaries. The plan hash
identifies the analysis. A separate SHA-256 digest covers all file bytes,
including the data pages. The writer hashes the output stream, rereads the
closed staging file and checks the two hashes before publishing the part.
It writes a hidden recovery receipt named `.part_….parquet.sha256` first.
The terminal manifest maps each filename to its digest in `part_sha256`.

Resume verifies committed parts against this map before updating any run.
For a part published just before a crash, recovery requires its receipt and
a matching file digest. Preserve the receipts when moving incomplete runs.
These checks detect corruption. To verify the provenance of a copied result,
retain an independent copy of the manifest or its checksum.

Every part must use the current production Parquet schema, with unique
chunk identifiers, exact row counts and ranges matching the BGEN chunk plan.
Keep the original part filenames. Resume checks each regular file against
the footer filename and the first and last chunk identifiers in write order.
An unexpected visible file or directory under `parts/`, including a backup
copy with a different extension, can change the dataset read by Arrow and
will block resume. Move backups outside the dataset and leave the files
unchanged until the process exits. See [Coordinating Writers](#coordinating-writers).

Part writes use hidden temporary files. Compatible resume removes recognized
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
`execution_plan_hash_sha256_v2`. This includes binary score-only runs. Both schema
versions remain `0`, so matching schema versions alone do not imply that
resume is possible.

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

All three modes record `execution_plan.genotype_summary_policy` as
`float64_moments_exact_constant_dosage_v2`. This includes the check for
exactly constant observed dosage in the [INFO calculation](algorithm.md).
Earlier `float64_moments_until_float32_boundary_v1` runs could report a
small positive value for a constant dosage. Use a fresh directory with
`resume = false` for those runs, even for a completed analysis or a panel
without constant variants. Keep old results and receipts together.

The execution plan records `table_input_dtype = "float64"` and `score_dtype = "float64"`.
These describe the inputs and internal score computation. For stored
statistics, inspect `execution_plan.output_writer`.

| Mode | Field | Value |
| --- | --- | --- |
| QT, BT score and approximate Firth | `result_statistic_dtypes` | `{"BETA":"float32","SE":"float32","CHISQ":"float64","LOG10P":"float64"}` |

This mapping participates in the execution plan hash for both dosage and
packed8. Resume checks each part against the expected physical schema.
Earlier all-single-precision QT or BT runs require a fresh output directory
with `resume = false`, even for 8-bit input or a completed run. Keep old
parts and receipts together. See [Output Files](output-files.md#result-schema).

QT keeps the `centered_scaled_float64_qr_tiled_score_v2` projection policy
and its historical inactive threshold in the plan. Existing QT runs with
matching policies, schema and inputs remain eligible for resume.

BT score and approximate Firth record `binary_covariate_policy` as
`centered_scaled_qr_exact_binary_scales_v4` in `execution_plan.jax_policy`.
This field identifies how the covariates are prepared before fitting the
binary null model. Version 4 constructs exact power-of-two factors during
basis refinement. If the field is missing or has a different value,
including `centered_scaled_qr_float64_single_predictor_v3`, start a new run in
a fresh output directory with `resume = false`. This applies to both
dosage and packed8, even for completed runs. Workbench and the strict
comparison workflow also check the current policy when they validate
completed BT outputs. See [binary covariate preparation](algorithm.md#binary-score-test)
for the refinement rule.

Both binary modes require `binary_score_validity_policy` set to
`weighted_qr_float64_integer_accumulation_v4` in `execution_plan.jax_policy`.
The previous `weighted_qr_float64_score_v3` lacks the extra accumulation
pass for integer dosages in single-predictor models. Start fresh when
upgrading any BT run, even if your design has more predictors. Approximate
Firth also records `binary_firth_selection_policy` as
`strict_float64_log10p_v1`. The binary threshold participates in the plan
as a double. Changing it can invalidate resume even when both values round
to the same single-precision number.

For BT approximate Firth, `execution_plan.jax_policy.binary_firth_projection_policy`
must be `weighted_residual_float64_v1`. This records the use of `float64` for
the square roots of the weights, the weighted projection matrix and the
residualized genotypes. If the field is missing or differs, start a fresh
output directory with `resume = false`, even for a completed run. This applies
to dosage and packed8. Workbench also checks the field before publishing
results. QT and BT score-only runs omit it and retain their existing resume
rules.

BT approximate Firth with the resolved `jax_packed8` backend also records
`execution_plan.jax_policy.binary_firth_packed8_policy` as
`orient_numerator_before_float32_v1`. The engine orients the integer dosage
numerator before converting selected dosages to `float32`. Check
`execution_plan.association_backend` to identify the resolved format.
A GPU run can also use `jax_dosage`.

For a packed8 Firth run with a missing or different policy, use a fresh
output directory with `resume = false`, even if the run completed or no
variants were selected for correction. Workbench checks this policy before
publishing results. QT, BT score-only and BT Firth dosage plans omit the
field and keep their existing execution plan hashes.

When the resolved backend is `jax_dosage`, CPU and GPU runs record
one precision policy under `execution_plan.jax_policy`.

| Mode | Field | Value |
| --- | --- | --- |
| Quantitative | `linear_dosage_precision_policy` | `oriented_float64_above_8_bits_v1` |
| Binary score and approximate Firth | `binary_dosage_precision_policy` | `oriented_before_rounding_all_widths_v2` |

The policy applies to the whole run, even if every record uses at most
eight bits. If an earlier dosage manifest lacks the field for its mode
or records a different value, start a fresh run in a new output
directory with `resume = false`. This includes QT dosage runs from
before the oriented policy. Runs using
`jax_packed8` omit both fields.

Quantitative manifests include the linear kernel settings. Older pre-release
quantitative manifests without those settings cannot be resumed; start a new
output directory so that every part uses the same numerical policy.

For quantitative traits, `execution_plan.jax_policy.linear_loco_policy` records
how the scan applies upstream Step 1 predictions and computes the chromosome
residual sum of squares. Its value is `upstream_standardized_residual_full_norm_v1`.
Start a fresh QT output directory after upgrading from a build whose manifest
lacks this field. Strict resume rejects the old parts before writing output.

Quantitative runs record `linear_score_status_policy` as
`invalid_score_failed_v1` under `execution_plan.jax_policy`. An invalid
score receives a failed status. Approximate-Firth runs record
`approximate_firth_sparsity_policy` as `orient_before_float32_carriers_v2` in the
same section. Their sparse eligibility check counts nonzero dosages after
imputation and allele orientation, separately from the carrier threshold.
These policies prevent a resume from mixing rows generated under different
rules.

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
