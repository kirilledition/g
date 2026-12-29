# Binding Layer Policy

| Status | Applies to | Owner |
| --- | --- | --- |
| Active contract | Native `_core` code under `src/binding` | Development maintainers |

## Purpose

The root Rust extension is the native host for the Python/JAX boundary. Domain
logic belongs in workspace crates. Boundary code owns only the coordination
that necessarily touches opaque Python handles, NumPy objects, `PyErr`, or the
Python CLI return object.

```text
crates/*    domain contracts, algorithms, scheduling, I/O, runtime, output
g-runner    CLI/run lifecycle coordination across domain crates
src/binding PyO3/NumPy adaptation and Python host callbacks
src/g       console bootstrap, JAX backend, JAX kernels
```

## Private Module Ownership

The private `engine` adapter implements the backend lifecycle. Its
`ffi_registration` module owns runtime-version checks and process-lifetime
CUDA target registration; `array_conversion` owns checked NumPy conversion
and immutable native-backed array owners. These modules do not register a
Python namespace or add wrappers around domain-crate services.

## Allowed

- The registered CLI entrypoint and its typed terminal result.
- Lazy construction of the Python JAX backend after `g-runner` completed
  native validation and runtime setup.
- Coarse backend lifecycle stages with direct typed NumPy arguments,
  including decoded/compressed transfer or shared-source preparation and selection.
- Retention of opaque Python JAX group, chromosome, shared-source, and
  device-result handles.
- Python signal checks, JAX configuration/device observation, and conversion
  of a concrete `PyErr` into runner-host callbacks.
- GPU-only loading of the official nvCOMP Python wheel and private typed-XLA
  FFI target registration around the capability-checked crate handler.
- GPU binary-Firth registration of the private `g-compute-cuda` typed-XLA FFI
  targets after their shared driver and device capability check.
- Supplying the current Python thread name to `g-runner` for telemetry labels.
- Checked conversion between Python/NumPy values and crate-owned types.

## Forbidden

- A second scheduler, queue protocol, or callback worker hierarchy.
- Python-owned BGEN delivery, input alignment, output, resume, or cleanup.
- Binding-owned telemetry state, serialization, writer, counter, or close
  lifecycle.
- Binding-owned CLI dispatch, process-global policy checks, stage timing,
  terminal rendering, or calls that sequence `g-interface`, `g-plan`,
  `g-runtime`, and `g-engine`.
- JSON or dictionaries between Rust domain crates.
- Public wrappers for crate APIs that production Python does not consume.
- Root aliases, migration adapters, deprecated names, or test/tooling exports.
- Per-variant Python calls.
- Calls into `g-genotype`, `g-input`, or `g-output` services. Type-only
  dependencies on their canonical `AssociationBackend` payloads are allowed
  for NumPy conversion; the binding must not orchestrate those crates or
  redefine or re-export their types.

CLI dispatch, process policy, timing, terminal rendering, and coordinated
engine execution are owned by `g-runner` and are Python-free. The root host
supplies one `AssociationBackend` implementation that calls:

```text
prepare_group
prepare_chromosome
transfer_batch | transfer_compressed_batch | (prepare_shared_source, select_shared_source)
compute_batch
materialize_batch
```

Backend construction receives the canonical `g-plan::Device` separately from
the mode-specific kernel plan. CPU and host-delivered GPU runs never import or
initialize nvCOMP. The first compressed packed8 group registers the
process-global private targets once. Each return signature has a distinct
XLA cache identity.

| Private target | Consumer | Device buffers |
| --- | --- | --- |
| `g.bgen.packed8_moments_deflate.v1` | Single-group linear and binary score-only association | Probability pairs, two exact dosage moments and validation statuses |
| `g.bgen.packed8_deflate.v2` | Approximate Firth | The same pairs and moments, two genotype counts for sparse selection and validation statuses |
| `g.bgen.packed8_source_deflate.v1` | Shared source | Full-source probability pairs and validation statuses |

For ordinary compressed batches the producer starts the transfer.
The compute queue holds either the input or a receiver for that input.
When that queue fills, the Rust producer waits for either a free compute
slot or a completed host result. A free slot allows the next transfer while
the previous result is still being materialized. Only the producer fills
this queue, and it checks capacity before transferring each batch.
Completed batches remain in FIFO order, and chromosome release still waits
for every outstanding batch.

For ordinary compressed approximate-Firth batches, Rust starts one upload
worker on first use. In the resident cache scope, the worker also handles
verified blocks that cannot fit in the remaining budget. The queue slot holds the batch
context and a single-use receiver. The worker owns the input until it can
publish a ready batch. The compute worker can process the previous batch
during that wait. Each completion channel holds one value so cancellation
cannot strand the worker on a send. The pipeline joins it on shutdown.

On Linux with a single local CUDA device, the producer copies the DEFLATE
bytes into pinned storage and submits a device copy on a nonblocking stream.
The upload worker waits for that stream before entering Python. It submits
the metadata via JAX, imports the slab with a single-use DLPack capsule and
checks slab, metadata and sample indices together with `jax.block_until_ready`.
The frozen metadata owner outlives its NumPy view. The DLPack consumer
owns the slot until its final release. Abandoning an unconsumed capsule
also releases its slot. A returned slot can serve another block only after
the upload has succeeded and the consumer has finished reading it.

The producer checks for a capacity miss on the single visible GPU only
when the source has a published generation. The active generation must
match, the selection must be contiguous and eligible, and the key must
be absent even among pending reservations. An unmatched byte entry could
still be promoted or release space. Its presence therefore keeps the
ordinary path, as does shared-source caching. Both admission and the
capacity check use the same padded array size. An accepted native upload
charges one miss. If the pool declines the transfer, the usual admission
path accounts for that block instead.

Each backend has four slots. A full pool or unavailable staging storage
uses the existing JAX upload path. Submission, stream synchronization and
context restoration failures abort the run. A failed or cancelled copy
is never reused. If the driver cannot confirm completion even during
cleanup, storage is left for process teardown. A late DLPack release
after backend shutdown delegates cleanup to a new thread so a driver
callback never calls CUDA. If that thread cannot start, the allocation
also remains until process exit.

The decoder compiles from uncommitted input shapes to preserve the JAX
placement of its outputs. Calling the ordinary JIT directly on a committed
DLPack input can change downstream floating-point results. The executable
cache holds at most 16 device and geometry combinations. Slab contents,
metadata and the actual sample indices remain runtime arguments.

The decoder checks readiness on every path. Only a successful wait on this
exact upload allows the decoder to skip a second wait. New and replaced
uploads always start unchecked. Other modes, shared sources and resident
cache fills still wait at decode. An upload error aborts dispatch before
nvCOMP can read an incomplete descriptor or DEFLATE stream.

All three targets accept a single contiguous `uint32` metadata buffer. Small
chunks use one row of offset, size and expected Adler-32 per logical variant.
For chunks of at least 1,024 variants the binding lends the four-column
schedule built by `g-genotype`. The first two columns index physical input
slots in decode order. The final two index logical outputs in original order
and carry the expected Adler-32 and the physical slot to read. This costs
four extra transfer bytes per variant. Only one layout crosses the boundary.

A scheduled batch of 16,384 variants uses two consecutive nvCOMP launches.
The first covers the 4,096 longest physical members. The second covers the
remaining 12,288 slots, including empty streams for duplicates. All other
batch sizes and three-column inputs use one launch. Both ranges share one
descriptor setup, one output slab and one finalizer on the XLA stream.
Each range uses its own slice of the pointer, size and status arrays.
The CUDA 12 wheel loads `libnvcomp.so.6`. With nvCOMP 6.1, the binding
calls `nvcompBatchedDeflateDecompressGetTempSize` on the same XLA stream
as each decompression launch. The query returns immediately. The temporary
buffer holds the larger of the two workspace requirements. Each launch
provides the per-chunk actual lengths and statuses required by nvCOMP 6.
No count or boundary is read back from the GPU.

Identical compressed members can share one inflated row. Each physical slot
has its own destination, and unused slots run the existing empty DEFLATE
fallback. Output slots are aligned to 128 bytes and reserve at least 32 bytes
after each row. Capacity, expected inflated length and checksum cover only
the original BGEN row. For 2,504 samples this changes the slot stride from
7,522 to 7,680 bytes, adding about 2.47 MiB per 16,384-row scratch buffer.
In the ordinary layout each logical CUDA block checks the slot index before
reading the descriptor status, nvCOMP status and inflated length. It verifies
the logical checksum and writes its own outputs. Invalid mappings get
descriptor status 2048 and neutral data. This preserves output order without
a device sort, a gather of the full genotype matrix or a host round trip.

The moments-only target also accepts compact output for a full four-column
schedule when all references fit in the first 13,312 physical slots. Both
nvCOMP ranges are unchanged. The compact finalizer writes probability pairs
and both integer moments in physical order, along with temporary status and
checksum arrays. A second kernel validates all 16,384 logical indices and
checksums. The output status vector is always in logical order, so two
references to the same slot can report different checksum results.
Only the linear backend requests compact output. Its score program
gathers the association fields and both moments back
into logical order before returning the device result. Compact output
requires an explicit width of 13,312 and a status length of 16,384.
All previously supported buffer dimensions preserve their layout.

For the supported diploid layout, finalization accounts for the expected
ploidy bytes in one step per row. Each thread still validates every assigned
byte. If any differs from 2, that thread applies exact corrections before
checking Adler-32, so a malformed ploidy and an invalid checksum are
reported independently. The layout limit of 126,789,562 samples permits
32-bit offsets within a row. Addresses across rows, weighted products
and checksum accumulators remain 64-bit.

The CUDA driver owns this per-call workspace. Allocation, descriptor
setup, inflation, finalization and release execute in order on the same
XLA stream on devices with memory pools. The cached CUDA context owns a
private pool with a 192 MiB release threshold. Only the driver can reuse
its free pages. The decoder keeps no live allocation between calls and
does not set the current pool or change its attributes. Context teardown
destroys the private pool before unloading the driver library.

If the driver denies private pool creation or reports it unsupported,
the decoder uses the previous stream allocator. Devices without pool
support use the synchronous driver allocator. Allocation failures
propagate through the FFI. Count the workspace separately from JAX's
allocator metrics when sizing workloads. For a 16,384-row batch of 2,504
samples the inflated rows alone require 120 MiB. See the
[workspace measurements](gpu-architecture-review-2026-12-23.md#private-cuda-workspace-pool).

The opt-in regression `test_scheduled_packed8_preserves_logical_rows_and_isolates_invalid_mappings`
runs with `GWAS_ENGINE_TEST_NATIVE_CUDA_PACKED8=1` in a GPU pytest process.
Use `just test-gpu-local` to register the targets with the synthetic
allele-symmetry CLI tests before the regressions. Keep the tests in one
pytest process because registration is process-local. The regression covers
all three return layouts, shared reads, a bad checksum, an invalid index,
unused slots and compute padding. With the same opt-in,
`test_scheduled_packed8_preserves_rows_across_inflate_split` checks aliases
across the boundary, including invalid descriptors on either side and
a valid stream with a short result in the second launch.

The association decoders derive floating-point moments in JAX from the same
exact integer totals. The static sparse-selection policy determines the target
before execution. With the optional in-process cache enabled, eligible
entries retain all moments and sparse counts for reuse across modes.
On a verified range hit, linear association borrows the cached mean and
square sum through a JIT entry point without input donation. The batch
keeps the arrays alive through dispatch even when a padded tail cannot
reuse native output columns. Binary association, fresh decodes and byte
comparisons keep private copies of any moments donated to XLA.
The cache never retains Rust-owned input buffers or association results.

Rust checks the status of every logical row and the bounds on both integer
sums during output materialization. A full-width cache entry records the
validation flag of the backend that decoded it. The flag holds no arrays.
For resident GPU backends the Python run host retains those flags until
the native CLI returns. Only a successful zero exit code marks them
complete. All pipelines have then drained, including the output checks.
A command containing several configurations confirms its flags together
after the last one succeeds.

On first reuse, a matching complete flag avoids another device readiness
query, host read and validation of these summaries. Padded entries always
require a local check because Rust sees only the logical prefix. The same
local check applies to unconfirmed entries, including a retry after failure
or interruption and reuse within the same CLI invocation. A successful
local check attaches a new flag to that entry alone. The cache checks
identity and buffer liveness on every lookup. Shared Firth sources keep
their separate full-source status check.

For a full block with a verified generation, the producer can bind an
opaque, frozen native owner to a resident reservation. Its one-time
slot receives the immutable native chunk handle after validation and
successful writer submission. A promoted entry uses the current
backend's success flag. A local recheck drops any unconfirmed owner.
The native handle holds only variant metadata and genotype columns.
It has no Python or GPU references and never holds a trait result.

On a confirmed hit the producer carries a clone of the handle beside
the JAX payload. The result tree omits the raw integer summaries.
The materializer still checks each association and Firth capacity.
Before writing, Rust checks the chunk identifier, length, metadata
store identity and exact slice. A separate coverage hint can size
the writer pool. This hint grants no permission to reuse a block.

The compressed GPU adapter supports immutable source sharing. The engine
enables it for up to eight linear groups or exactly eight binary score
groups sharing all pending ranges. Approximate Firth keeps sequential
group delivery. The engine owns eligibility, memory admission, resume masks,
and all cleanup ordering. The binding only adapts one owned compressed payload
to immutable NumPy views, retains the Python source handle, and converts each
group's selection to an ordinary transferred batch. Group-specific statistics
are private because compute kernels may donate them. Source release attaches
Python after the engine has drained every consumer; it does not introduce a
second scheduler or Python-owned input lifetime policy.

Only GPU binary-Firth backend construction registers the optional component
and Firth solver targets. The private `g.firth.solver.v1`
target accepts the initialized state, both iteration budgets and a static
choice of pseudo-Firth or Newton iterations. It returns the final state
for the shared likelihood test.
The binding enables the static CUDA
capability in the typed JAX configuration only when both registrations
succeed. Selection is automatic.
Capability or registration failure selects the JAX implementation and does
not affect packed8 target registration.

## Namespace Policy

The complete production namespace is:

```text
g._core.cli       run, NativeCliRunResult
```

Every registered item must appear in `src/g/_core.pyi`, and every stub item
must be registered. The JAX backend bridge is private and does not create a
Python extension namespace or exchange-object compatibility surface.

`g.jax_backend` owns the concrete numerical backend classes imported by Rust.
Its private `g.backend` package owns residency payloads in `contracts`,
persistent sample selections and genotype transfers in `transport`, and
logical output selection plus the combined host transfer in `materialization`.
Complete batches pass directly to `jax.device_get`. For a padded tail or a
resumed subset, one compiled selection trims the arrays and preserves the
requested phenotype order. Both paths check the full Firth candidate count
after the transfer.

For [two-bit hardcalls](../public/performance-guide.md#reuse-exact-genotypes-from-host-memory),
the native bridge lends a read-only NumPy view to the transfer worker.
A frozen owner pins the shared Rust allocation for the lifetime of the
view. The compute worker expands device words and constructs the usual
packed8 summary and status arrays. No new public binding is required.

The optional `packed8_cache` scope retains decoded device arrays. Before
index publication it also retains exact copies of the metadata and used
compressed bytes. Only the native reader issues a process-local generation
when it publishes a fresh verified index. Eviction, source changes and
uncached parses cannot reuse an old generation. The engine asks the backend
for a resident input before packing the range. A hit requires that generation,
logical range, padded width, slab size, device and full contiguous sample
geometry. A miss uses normal packing. A matching byte entry can be promoted
after exact comparison, releasing the host copies. Promotion preserves
the entry's validation state and donation rules. An unverified caller
must pass `None` for the generation. Neither a path nor a user-provided file
identifier authorizes the fast path.

Prepared inputs use the same bounded compute queue, chromosome barriers,
materialization and output checks as newly transferred blocks. Only the
producer accesses the execution context's maps and byte budget. On a miss
it reserves space and passes a single entry with the uploaded operands.
The compute worker waits for the upload, submits the full decode and
publishes its payload through that entry. The worker then selects the
private association operands. A replacement upload cannot inherit the
reservation. A missing payload is never a hit. A retry or construction
of the next backend reclaims unfinished reservations. Final source checks
still run when every block hits. The engine continues to own native
input/output lifetimes.

For a scope with `share_firth_sources` enabled, the Firth producer can
retain the identity decode in that same budget. Only a published native
generation, device and matching source block geometry authorize reuse.
The key excludes the group selection because no selected data are stored.
The producer checks full-source statuses before first reuse and derives
each group's pairs, moments, statuses and sparse flags independently. It
keeps the original sequential group schedule, including resumed subsets.
An unverified index, a source over 128 MiB or insufficient capacity leaves
the ordinary upload path in place. A generation change retires all retained
source blocks.

Shared-source preparation retains validated packed pairs and statuses only. Each consumer
derives its own numerical statistics without donating the source buffers.

## Placement Test

Move code to a domain crate whenever it can use crate-owned Rust types and
errors. Opaque Python state and `PyErr` are generic backend/error parameters,
not reasons to keep BGEN, output, buffer, numeric, or scheduling policy in the
binding. The same rule applies to telemetry lifecycle: only Python thread-name
lookup belongs here. Prefer deletion or a direct owner-type import over a
forwarding adapter.

## CPU Binary Dosage Ownership

The CPU JAX adapter opts into binary32 dosage batches for binary score-only
runs. The reader converts imputed dosages on the existing Rayon pool
before queueing them. It recycles only private binary64 scratch. NumPy
takes ownership of each binary32 allocation, so a later decode cannot
overwrite a queued batch. Linear dosage batches keep binary64 storage.

## Materialized Result Ownership

Materialized association columns are copied once from NumPy into Rust-owned
vectors before the asynchronous output pipeline accepts them. Output then
moves those vectors into Arrow buffers without copying the statistic values
again. A NumPy read-only flag does not establish allocation ownership: with
the JAX 0.11.1 CPU runtime, `device_get` can return a NumPy view whose
base is a `PyCapsule`, whose `owndata` flag is false, and whose allocation is
shared with the JAX array and later calls to `device_get`.

Keeping such a Python reference alive cannot transfer the allocation to a
Rust vector or establish exclusive storage ownership. Any future removal of
this copy must specify the allocation owner, asynchronous writer lifetime,
and interaction with JAX buffer donation; it must also preserve trait-major
ordering for strided and Fortran-contiguous NumPy arrays. Conversion uses
the row-major contiguous fast path and logical iteration for other layouts.
Current conversion tests check independent result ownership after the source
storage changes, along with row-major, Fortran-contiguous, and strided ordering.

An allocation-and-copy microbenchmark on Leibniz on 2026-10-06 covered 26 full
chunks of 16,384 variants, or 425,984 variant rows. Each chunk copied four
float32 association columns and uint8 correction codes with shape
`(trait_count, 16384)`, plus two uint64 and one uint32 packed8 statistic columns
with shape `(16384,)`. The raw genotype statistics are copied once per variant,
independent of trait count. All copied columns remain owned simultaneously until the end of each chunk.
Median times over 21 runs were 8.31 ms for one trait (15.76 MB), 83.18 ms for
16 traits (124.39 MB), and 250.33 ms for 64 traits
(471.99 MB). These measure the isolated ownership copy, not an end-to-end
application speedup; the probe uses a full final chunk and includes correction
codes even when an analysis would omit them. Larger trait counts make allocation
and buffer reuse worth investigating, but these measurements do not establish
an end-to-end benefit from sharing JAX allocations. The explicit ownership
boundary remains until a safe shared-buffer contract is qualified.
