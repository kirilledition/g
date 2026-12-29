# Public API

## This crate owns

Python-free GWAS orchestration: association backend execution, bounded batch
scheduling, consuming run preparation/execution, BGEN/input ownership,
preflight, output lifecycle, resume, genotype delivery negotiation, and
terminal writer completion/abort policy. Terminal rendering belongs to
`g-runner`.

## Public types

`RunHooks`, `EngineRunError`, `AssociationBackend`, completed phenotype
artifacts, and the engine-owned group and materialization envelopes used by the
private PyO3 JAX adapter. Backend capability and transfer-preparation enums are
owned here with the backend lifecycle; genotype batches, compressed transfer
descriptors, and raw statistics remain owned by `g-genotype`. Input and output
payloads remain owned by their domain crates and are referenced directly rather
than mirrored or re-exported. Run preparation/execution state, upstream error
types, and scheduler reports remain internal implementation details.

`EngineRunError::StageTiming` carries completed artifacts when only the
per-phenotype timing report failed. An interrupted run with the same
diagnostic failure retains its typed interruption after a successful flush.
A failed flush remains an execution failure.

`AssociationBackend::supports_binary_dosage_storage` defaults to false.
A backend that opts in can receive independently owned binary32 dosage
arrays for binary traits on the host dosage path. Linear deliveries still
use binary64 dosages. Packed inputs retain their original representation.

The backend receives aligned phenotype, covariate and chromosome prediction
matrices as binary64 buffers. Quantitative preflight and computation preserve
this precision. For binary traits the input values were parsed as binary32
before lossless widening and the backend restores binary32. Materialisation
uses the output crate's mode-specific statistic batch. Linear results require
binary64 columns and binary results retain binary32 columns.

`RunHooks` associates the backend error type and can recover a typed host
interruption from it. The engine performs this classification before choosing
graceful output flushing or ordinary failure abort; it never identifies signals
from error-message text.

## Public functions

Invoke the coarse coordinated run entry point used by `g-runner`. Its backend
initializer receives the canonical plan only after native preparation and strict
resume reconciliation succeed. The runner supplies an already initialized backend
for fresh analyses and a deferred initializer for explicit resumes. Fully committed
runs retain normal delivery,
progress, interruption, and output completion handling without invoking the
initializer. Initialization failures abort prepared output; typed interruptions
flush it and record interruption metadata.

## This crate must not expose

Scheduler internals, raw BGEN/input/output services, writer sessions, buffer
pools, planning helpers, callback types, PyO3 classes, Python objects, or JSON
compute payloads.

## Performance constraints

Compute boundaries remain chunk-oriented. Matrices have explicit layouts,
decoded and device-result queues are bounded, active traits and output
precision are applied before device-to-host transfer, and each backend-bound
genotype, phenotype, covariate, and single-use LOCO allocation moves into NumPy
ownership without a full-buffer copy. One compute worker, one materialization
worker, and one bounded channel set serve each active delivery. Drained
transitions explicitly release and acknowledge each replaced backend state
before its successor is built. Resume planning drops fully committed groups
before sample selection. Resume-aware prediction use counts drop unused
chromosome matrices and transfer the final remaining allocation. Avoid
per-variant dynamic dispatch, hidden serialization, repeated prediction-list
parsing, and clone-heavy adapters. Shared metadata and output columns come
directly from `g-genotype-contracts`, with no engine-owned mirror. Device
batches receive the native genotype mean directly; output observation counts
are not duplicated into the compute payload. Binary correction codes use their
natural one-byte domain until output maps them to dictionary labels.

The backend advertises compressed-delivery capability once. Compatible zlib
sources normally use raw-DEFLATE packed8 transfer. A backend advertising
`supports_prepared_hardcalls` can receive a range of the prepared two-bit
matrix for sequential packed8 delivery. The session checks eligibility
before the first batch. This route uses host transfer preparation and
the same packed8 device summary validation. The capability defaults to
false. With `compute.mixed_genotype_delivery`
enabled on GPU, a zlib source with both compatible and dosage-required chunks
uses the mixed backend. The engine resolves that choice against the entire
chromosome-aware chunk plan and records it in the manifest. Each pending chunk
with a dosage-required variant receives host dosage decoding. The other
pending chunks determine the compressed slab shape. A group with only dosage
chunks left needs no compressed transfer preparation. Mixed groups execute
individually, each with its own aligned sample selection. The pipeline
borrows group state so sample selection is prepared once. When a backend
opts into upload prefetch, the upload worker takes ownership of the
transferred input. Its `wait_for_upload` returns the ready input or an
error. The backend can retain shared group state until that handoff.
Host-decoded statistics
travel through the backend's opaque
batch lifecycle without cloning; compressed batches materialize exact integer
summaries, which the genotype crate validates and converts on the
materialization worker before any writer sees the batch.

On error or cancellation, the compute worker closes the device-result
queue and waits for materialization to finish before releasing the active
chromosome. The scheduler reports the first worker error even if cleanup
also fails. Normal chromosome transitions still drain submitted batches
before handing the chromosome back to the backend.

After the writer completes, the coordinator returns the saved output paths
even if a final progress or telemetry event fails. Errors in the actual
write or manifest commit still propagate to the runner.

Eligible GPU backends can advertise immutable shared-source batches. Source
preparation or selection returning `None` after admission is a typed delivery
failure. Linear tiles admit two to eight packed8 groups and share a decode when
multiple groups need the same range. Binary score requires eight groups with
identical pending ranges. Each group keeps its own sample selection, statistics,
chromosome transitions, LOCO use counts, progress and writer lanes. The engine
drains the pipelines before releasing the shared source. On failure the engine
aborts and joins the pipelines before releasing the source and group states.

Admission uses checked arithmetic. Full-source pairs and statuses have a
128 MiB limit. Combined group, chromosome and selection arrays have a 64 MiB
limit. Linear group and chromosome arrays use binary64, with uint32 selection
indices. Estimated private batches have a separate 768 MiB limit per tile.
Each quantitative variant contributes two packed bytes per selected sample,
36 bytes for exact totals, status and binary64 moments, and 32 bytes per trait
for the four association statistics. Compiler workspaces, preparation
temporaries and allocator reservations require additional memory.
Unsupported modes, singleton groups, disjoint pending plans, incompatible input,
and oversized geometries retain ordinary delivery. Fully committed resumes
still initialize no backend or source state.

## Allowed downstream users

`g-runner` and the root native JAX backend adapter.
