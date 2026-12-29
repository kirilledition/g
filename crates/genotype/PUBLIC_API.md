# Public API

## This crate owns

BGEN mmap/index/decode for uncompressed, zlib, and Zstandard Layout 2 files,
immutable per-delivery read sessions, chromosome-homogeneous chunk planning,
owned decoded genotype batches, and genotype preprocessing summaries. It also
owns validated zlib-to-raw-DEFLATE host packing, compressed transfer
descriptors, and exact device-summary conversion for the compressed GPU
delivery path.

## Public types

`BgenReaderCore`, `BgenReadSession`, `DosageBatchWithInfo`, `RegenieInfo`, `BgenError`,
`GenotypeError`/`GenotypeResult`, chunk and statistics contracts, the canonical
`GenotypeBatch`/`GenotypeBatchPayload`, `OwnedGenotypeBuffer`,
`PooledPacked8Buffer`, and the typed `Packed8Compatibility` negotiation result.
Compressed delivery exposes `CompressedPacked8Batch`, its opaque run-planned
layout, one immutable session transfer descriptor with contiguous or indexed
sample selection, and the canonical exact-integer device statistics payload.
The optional `GenotypeBatchPayload::Hardcalls` holds a shared
`HardcallMatrix`. Its checked `rows` method borrows a consecutive range
of full-source rows with 16 two-bit calls per little-endian word.
Backend capability and group preparation belong to `g-engine`. Shared
output-facing metadata and columns are owned by `g-genotype-contracts` and are
not re-exported here.

`OwnedGenotypeBuffer::Dosage` stores variant-major `f64` values.
`BgenReadSession::with_binary_dosage_storage` enables
`OwnedGenotypeBuffer::BinaryDosage` for binary traits only. The reader
rounds imputed values to `f32` before returning the batch and recycles
the private `f64` allocation. Each result owns its own `f32` storage.
`ChunkComputeStatistics` retains genotype means and optional imputed
dosage square sums in `f64`. With `retain_imputed_dosage_square_sum` enabled,
linear tests decode probabilities to binary64 before imputation. The
unphased eight-bit path accumulates exact integer moments. Other widths
and phased inputs form the unscaled dosage numerator before division
and accumulate both moments with compensated binary64 summation.
For binary tests the policy omits the square sums, preserves the
existing unphased eight-bit binary32 reciprocal multiplication
and supplies the observed mean for binary32 conversion at transfer.
Packed genotype pairs remain bytes. Output frequency and INFO retain
binary32 storage and refer to observed calls.

The optional Firth sparse mask compares the observed minor allele count
to the strict cutoff of 50 using integer probability numerators before
scaling. Orientation uses those same observed counts. The zero count
must cover at least half of all selected samples, including missing calls
in the denominator because they receive the observed mean. Generic
decoding counts exact endpoints before binary32 conversion. The unphased
eight-bit path retains the GPU-compatible upper bound for flipped zeros.
The compute backend rechecks nonzero dosages after orientation and
imputation, then requires a nonempty carrier set. The separate carrier
threshold never changes the observed minor allele count.

## Public functions

`BgenReaderCore` opens and indexes a BGEN, reads metadata, plans
full-scan chromosome-homogeneous chunks, resolves packed8 compatibility through
a best-effort persistent fingerprint cache tied to the exact opened file, and
creates a `BgenReadSession` from one sample selection. The immutable session
uses the crate-owned 32-variant decode-tile policy and decodes owned
variant-major dosage or validated packed8 batches. Sample selection is
session-local, decode-tile policy is private and fixed, and no process-global
decode state is exposed. Source metadata is captured from the opened file and
rechecked after indexing, before each session, and after delivery. The exact
opened-file identity is also exposed to the engine for strict output-manifest
compatibility. Callers obtain the identity directly from the reader.

`BgenReaderCore::regenie_info` computes posterior INFO for an explicit
variant range on unphased diploid Layout 2 data in reference-first order.
The phenotype and union selections use unique zero-based BGEN sample
indices. The former must be a subset of the latter. Pass identical selections
for an individual scan. The optional calculation validates all source calls
and checks source identity before and after decoding. It accumulates observed
calls in file order using binary64 and subtracts the omitted samples' totals
from the union totals to reproduce the joint calculation. Each `RegenieInfo`
holds unrounded `trait_info` and `union_info`. Fixed alleles return one,
empty observed sets return `NaN`, and negative scores remain negative.

`BgenReadSession::decode_dosage_batch_with_info` returns `DosageBatchWithInfo`
with a padded `genotypes` dosage batch and an `info` vector covering only
logical variants. The optional union defaults to the session selection.
The session caches the first membership mask and checks the union before
reuse. Changing the union on the same session is valid. Each variant uses
one probability block read and one validation pass. Packed probabilities
feed dosage and posterior moments together. Complete eight-bit calls retain
the SIMD dosage path and accumulate INFO directly from the validated bytes
in file order. Neither the dosage precision policy nor the compute tail
changes the binary64 INFO calculation.

`BgenReadSession::prepared_hardcalls` is opt-in through an absolute
`GWAS_ENGINE_HARDCALL_CACHE_DIR`. It requires full identity selection,
validated zlib packed8 input and exact complete calls throughout. It returns
`None` for ineligible input. Opening a persisted matrix verifies the source
and payload checksums. Only a published index generation can reuse the
process-local result, including a rejection. Keys pair that generation
with the requested cache directory. The least recently used entries
are evicted to keep at most `BGEN_INDEX_CACHE_CAPACITY` results and
2 GiB of matrix payloads in total. Active batches can outlive eviction.
Callers must still finish the read session.

A complete compatibility scan validates every file sample and records one
dosage-required bit per source variant. The versioned persistent cache binds
the bitmap checksum to the opened-file fingerprint. Old whole-source markers,
invalid lengths, set padding bits and checksum failures trigger a full scan.
Sources with whole-second change timestamps can publish a new validation
entry only after the index observation window described below.
`supports_compressed_packed8` checks a nonempty zlib range against this
validated bitmap. Both layout planning and packing reject any range that
includes a dosage-required variant. The host packed8 path still requires
compatibility across the entire source.

Repeated opens can share immutable metadata and offset arrays within one
process. The index cache holds up to `BGEN_INDEX_CACHE_CAPACITY` (eight)
sources, including observations on probation. Each pins one descriptor to
prevent inode reuse. The cache retains no mapping or genotype payload.
The least recently used source leaves first when all slots are occupied.
A 256 MiB aggregate limit also evicts the least recently used published
indexes as needed, preserving pending observations. Cache identity
uses device, inode, nanosecond change/modify times, and size from the newly
opened file. Aliases of the same unchanged file can share an index. Every open
still validates its header and embedded sample block, maps its own file, and
checks both the opened descriptor and configured path before returning. Failed
parses are not cached. An index larger than 256 MiB is used without
retention. Cache entries live until eviction or process exit. Active readers retain
their own shared references independently of cache eviction. The 256 MiB
allocation budget includes shared index buffers, Arc reference counts, and
alignment padding. The cache table and allocator overhead are additional.
Process RSS can exceed this budget.

Index admission requires at least two monotonic seconds observing the same
file identity, followed by a fresh successful parse. During this probation
only the descriptor and identity are retained; an index parsed during probation
is never reused. This avoids stale indexes when a same-size rewrite restores
mtime within a filesystem's one-second ctime granularity, without relying on
client/server wall-clock agreement. The first two opens can therefore parse
even old data, and additional opens inside probation also parse. There is no
blocking wait in application opens; later opens promote or reuse naturally.
Any observed source-identity change restarts probation. Benchmark hit timings
perform probation and promotion outside the timed region.

For compatible zlib sources, `BgenReaderCore` derives one opaque compressed slab
layout from the actual pending chunk plan; non-zlib sources return no compressed
layout so callers can retain host delivery. `BgenReadSession` exposes invariant
sample-transfer geometry once and packs each logical chunk as aligned raw-DEFLATE
members plus interleaved offset, size, and Adler-32 metadata. Compute-only tails
remain in the canonical batch geometry and are not fabricated as compressed
members. Device raw sums, square sums, and status codes are validated and
converted to output allele frequency, observation count, and INFO through the
same per-variant formula used by host preprocessing.

`CompressedPacked8Batch::member_metadata()` always retains the three logical
fields. For chunks of at least 1,024 variants, `scheduled_member_metadata()`
also exposes a borrowed four-column schedule. The first two columns describe
physical offset and length in descending length bins (lengths of 8,191 bytes
or more share one bin). The last two columns hold each logical variant's
expected Adler-32 and physical row index. A matching length and checksum
nominate a candidate for reuse. The packer must also compare every compressed
byte, excluding alignment padding. Collisions can cost a reuse opportunity
without merging distinct payloads. Both the schedule and scratch space return
to the session pool with the slab.

## This crate must not expose

Sample/phenotype alignment, output schema/writers, runtime/JAX policy, engine
scheduling, callback queues, PyO3 classes, or public `debug`, `ffi`, or
`internal` modules.

## Performance constraints

Batch-oriented APIs only. Owned decode reserves the final typed vector,
initializes its spare capacity, and publishes its length only after every tile
succeeds. Packed8 delivery reuses a session-owned bounded pool; the immutable
pooled buffer can outlive its read session and returns its allocation only when
the final downstream owner drops. No raw address/count wrapper crosses the crate boundary. Produce
immutable contract metadata slices, store variant IDs in a contiguous UTF-8
arena, dictionary-code repeated chromosome/allele text, reuse the dictionary
code across each contiguous chromosome run, and avoid per-variant heap
ownership, public calls, or JSON conversion. Normal
preprocessing reuses the dosage-sum allocation for the final genotype-mean
vector after INFO and sparse-candidate calculations; output observation counts
remain output-only and are not cloned or transferred to JAX. Nullable INFO
statistics use a contiguous `f32` value column and an Arrow-compatible packed
validity bitmap instead of per-value `Option` storage.
Compressed batches use the run-planned maximum actual slab length so every hot
JAX submission retains one input shape. The bounded session pool keeps that
storage initialized at full length across drops; each pack overwrites only real
member bytes and logical metadata, without clearing alignment gaps or the unused
suffix. Indexed sample conversion is allocated once per session, while identity
selection is represented as a zero-start contiguous range.
Batch geometry exists only on `GenotypeBatch`; compressed storage contains only
the slab and member metadata it owns.

BGEN indexing constructs shared metadata through the always-on contracts
validator once. A parser-created invariant failure is reported contextually as
`BgenError::InvalidFormat`; successful chunk access retains the existing shared
store and performs only constant-time range validation.

## Allowed downstream users

`g-engine` and the private root PyO3 `AssociationBackend` adapter. The adapter
consumes genotype-owned buffer and statistics types directly without invoking
reader services.
