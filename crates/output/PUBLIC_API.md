# Public API

## This crate owns

Output run preparation, manifest compatibility, resume validation, and chunked Parquet writing.

## Public types

`OutputManager`, `OutputDeliveryState`, `CompletedOutputRun`, opaque output
writer sessions, native chunk handles, typed manifest inputs/fingerprints,
`ManifestFileFingerprintCache`, `Regenie2StatisticBatch`, `StatisticColumns<T>`,
and `OutputError`. Strict on-disk reconciliation is fixed policy owned by
this crate.

Each `Regenie2StatisticBatch` owns four trait-major vectors of identical
shape and precision for `BETA`, `SE`, `CHISQ`, and `LOG10P`. Each vector
contains `trait_count() * variant_count()` values.

| Batch variant | Column storage | Parquet association columns | `output_schema_version` |
| --- | --- | --- | --- |
| `Linear` (QT) | `StatisticColumns<f64>` | Float64 | 1 |
| `Binary` (BT score only) | `StatisticColumns<f32>` | Float32 | 0 |
| `BinaryFirth` (BT with approximate Firth) | `StatisticColumns<f64>` | Float64 | 2 |

Every chunk in an approximate-Firth run uses `BinaryFirth`, including
chunks without selected candidates. Uncorrected rows retain the original
Float32 score values widened exactly to Float64. A corrected row retains
all four Float64 values. This adds 16 uncompressed bytes per result row
compared with score-only output.

All three schemas preserve Float32 `A1FREQ` and nullable Float32 `INFO`. Linear
batches require `correction_code: None`. Binary batches can supply one
`u8` correction code per value. Omitted codes use the score/success labels.

## Public functions

Plan and initialize output runs through `OutputManager`, select delivery state,
write validated trait-major chunks, and complete, interrupt, or abort the owned
run. `OutputManager::open` only inspects paths and existing manifest hints.
Filesystem mutation starts in `initialize` after the complete output plan and
headers validate. Individual writer-session lifecycle methods remain
crate-private.

Normal and interrupted finalization drain every writer in bounded batches.
The first data or manifest failure in plan order takes precedence over any
timing failure. `OutputError::StageTiming` means all terminal manifests
were published. It carries the completed output paths for a normal finish
and an empty list for an interrupted finish.

`write_regenie2_multi_trait_chunk` consumes a typed batch in active trait
order. A missing index slice selects all writers in order. A supplied slice
selects the writers for a partial batch. Before submitting any rows the
function checks the selected sessions' output modes, all column lengths,
and the shape against the chunk and active writer count.

For runs with an INFO cutoff, `NativeChunkHandle::with_regenie_info` takes
one posterior score and one retention flag per input variant. The caller
decides retention in Float64. The writer stores the selected scores as
Float32 and applies the same selection to every column after splitting
the full trait-major batch. `NativeChunkHandle::row_count()` and the
committed variant range describe the original input. A commit's
`row_count` counts retained rows, including zero for a completely filtered
chunk. An empty part retains its schema and chunk commits for resume.

The planned ranges must cover every input variant exactly once from index
zero. Writers reject off-plan deliveries and duplicates, including resumed
chunks. Completion requires one matching commit per planned chunk for each
phenotype. Interruption permits partial coverage.

All runs set `execution_plan.output_writer.parquet_part_binding` to
`execution_plan_hash_v1`. Every part must be a regular file with its
original name and unique `g.output.chunk_commits` and
`g.output.execution_plan_hash` footer entries. The latter must match the
phenotype's manifest even for parts recovered after a crash.

Filtered runs add `execution_plan.info_filter` with policy
`bgen_posterior_float64_v1`, scope, decimal `minimum_info` and hexadecimal
`minimum_info_bits`. Joint filtering also requires
`CurrentRunManifestHeaderInput::info_union_fingerprint`. Generate it with
`fingerprint_info_union` from the ordered BGEN sample indices used for INFO.
The function hashes the number of indices followed by the indices, each
encoded as a little-endian unsigned 64-bit integer. Each filtered part's
`g.output.info_filter_plan_hash` footer entry must match that phenotype's
`execution_plan_hash`. Unfiltered runs omit both additions and continue to
require one output row per input variant.

The manifest's `schema_version` remains 0. The association mode and correction
plan determine `output_schema_version` and
`execution_plan.output_writer.result_statistic_dtype`. Both binary modes
retain `execution_plan.score_dtype = "float32"` and the genotype summary policy
`float64_moments_exact_constant_dosage_until_float32_boundary_v2`.
For QT the execution plan hash covers both `float64` dtype fields, the
genotype summary policy `float64_moments_exact_constant_dosage_v2`
and the LOCO policy
`scaled_prediction_full_null_variance_v1`. QT also fingerprints
`linear_reduction_policy`, `linear_variance_policy`, `linear_score_status_policy`
and `linear_tail_policy`. CUDA quantitative runs use
`independent_trait_reductions_cuda4_v3` for four-row trait tiles. CPU
quantitative runs retain `independent_trait_reductions_v2`. The variance policy covers the exact rejection of
constant dosages when the leading covariate is an intercept.
Approximate Firth fingerprints `approximate_firth_sparse_dispatch_policy`
for the exact observed minor allele count and the check of imputed
nonzero dosages after allele orientation. It also records
`approximate_firth_projection_policy` (`weighted_residuals_float64_v1`)
for the weighted genotype residuals and
`approximate_firth_pseudo_iteration_policy` (`dense_cap_sparse_half_v1`)
for the dense and sparse iteration limits. QT and BT score-only plans
omit all three fields. The genotype summary policies require exactly zero dosage
INFO for constant observed dosages with positive expected variance.
The optional posterior INFO filter retains its separate policy.

Strict resume validates the manifest and the ordered fields of every
existing part before modifying the run. An incompatible numerical policy
requires a fresh output directory even when the physical schema matches.
Restart any older Float32 Firth run in a new output directory.

`ManifestFileFingerprintCache::register_indexed_prediction_file_fingerprint`
accepts a path, metadata, and exact SHA-256 captured by one verified indexing
read. It rechecks source identity before storing the fingerprint.
`build_prediction_loco_file_fingerprint` reuses registered fingerprints only
while the configured path still resolves to the registered source.

## This crate must not expose

BGEN internals, sample alignment internals, engine scheduler queues, runtime
telemetry sinks, PyO3 classes, or public administrative submodules.

## Performance constraints

Write chunk batches through handles and array views. Do not serialize Rust
crate-to-crate data through JSON; JSON exists only inside manifest persistence.
Prediction fingerprints reuse the raw-byte whole-file digest captured during
input indexing. The output cache independently checks canonical path, device,
inode, nanosecond ctime and mtime, and file size. Registration pins each
configured prediction path to that identity: observable changes or symlink
retargeting fail instead of hashing a replacement, and re-registration cannot
replace an existing pin. Unchanged aliases share the cached fingerprint;
conflicting digests for one identity are rejected. Other unregistered file
fingerprints retain their ordinary metadata-based refresh behavior.
The content snapshot moves to the indexing read; metadata validation does not
guarantee detection of every concurrent edit on coarse-timestamp filesystems.
Input's deferred row hashes continue to validate consumed prediction bytes.
This digest reuse preserves the canonical path and SHA-256 of every original
byte. The separate output schema and numerical policy checks still apply to
unchanged inputs.
Consume canonical `g-genotype-contracts` columns directly; output must not
depend on the BGEN implementation crate or introduce adapter mirrors.
Fresh multi-trait chunks select all writer lanes without constructing an
identity-index vector; only partially resumed chunks carry explicit indices.
Each delivered chunk constructs one output-owned Arrow metadata handle shared
by its trait writers; only sample-dependent statistics are materialized per
phenotype group.
Metadata-handle construction rejects string columns beyond Arrow's 32-bit
`Utf8` offset limit before lazy writer-side array construction can panic.
Normal writes do not collect detailed timers or traverse Arrow memory; that
instrumentation is enabled only for explicit stage timing/profile modes.
Completion and interruption publish validated worker commits and terminal status
in one atomic manifest replacement after all writer tasks finish successfully.
The manifest lock covers loading, commit validation, and persistence. If this
write fails with new commits, one commit-only fallback preserves the exact prior
status and interruption field; completion still returns an error. Both errors
are reported if fallback persistence also fails. Empty-commit finalization uses
one status update without fallback. The manifest-commit timing includes this
terminal transaction; it does not indicate a separate status write.
Binary correction codes remain `uint8` through device, host, and Arrow staging;
the writer maps them to the existing method/status dictionaries only when it
builds the final record batch.
Parquet parts use version-2 delta fallbacks, 16,384-row internal write batches,
and byte-stream-split encoding for every floating-point result column. These
physical encodings must not change the logical output schema.
Persisted row and chunk counts use checked signed 64-bit arithmetic because the
manifest contract is JSON integer based; overflow must fail before mutation.
The fixed `(FID, IID)` input invariant is not serialized as a configurable
manifest field; input fingerprints and aligned-sample fingerprints cover the
concrete files and selected cohort. Runtime compute-group fingerprints are
required rather than nullable, including the aligned phenotype matrix digest
that prevents mixed-trait resume.

## Allowed downstream users

`g-engine` and the private root PyO3 `AssociationBackend` adapter. The adapter
constructs the output-owned statistic batch directly without invoking writer
services.
