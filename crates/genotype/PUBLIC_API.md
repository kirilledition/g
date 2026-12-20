# Public API

## This crate owns

BGEN mmap/index/decode for uncompressed, zlib, and Zstandard Layout 2 files,
immutable per-delivery read sessions, chromosome-homogeneous chunk planning,
owned decoded genotype batches, and genotype preprocessing summaries. It also
owns validated zlib-to-raw-DEFLATE host packing, compressed transfer
descriptors, and exact device-summary conversion for the compressed GPU
delivery path.

## Public types

`BgenReaderCore`, `BgenReadSession`, `BgenError`,
`GenotypeError`/`GenotypeResult`, chunk and statistics contracts, the canonical
`GenotypeBatch`/`GenotypeBatchPayload`, `VariantMajorFormat`, `OwnedGenotypeBuffer`,
`PooledPacked8Buffer`, and the typed `Packed8Compatibility` negotiation result.
Compressed delivery exposes `CompressedPacked8Batch`, its opaque run-planned
layout, one immutable session transfer descriptor with contiguous or indexed
sample selection, and the canonical exact-integer device statistics payload.
Backend capability and group preparation belong to `g-engine`. Shared
output-facing metadata and columns are owned by `g-genotype-contracts` and are
not re-exported here.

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
compatibility; callers do not restat it from the configured path. The cache
stores typed compatible and dosage-required outcomes so an incompatible source
is not rescanned on every run.

`BgenReadSession::decode_variant_major_batch_with_format` selects one
`OwnedGenotypeBuffer` per decoded dosage batch. The selection includes
both phased and unphased records and applies to zero-filled compute padding.

| Requested `VariantMajorFormat` | All records at most 8 bits per probability | Any record at 9–32 bits |
| --- | --- | --- |
| `Dosage` | `Dosage(Vec<f32>)` | `Dosage(Vec<f32>)` |
| `LinearScore` | `Dosage(Vec<f32>)` | `OrientedDosage64(Vec<f64>)` |
| `BinaryScore64` | `OrientedDosage64(Vec<f64>)` | `OrientedDosage64(Vec<f64>)` |
| `BinaryScore` | `Dosage(Vec<f32>)` | `OrientedDosage64(Vec<f64>)` |
| `OrientedDosage` | `OrientedDosage(Vec<f32>)` | `OrientedDosage64(Vec<f64>)` |

`Dosage` and the reported statistics retain ALT orientation. Both
oriented buffers use REF where the original `f32` ALT mean exceeds one
and ALT elsewhere. In `LinearScore` batches with `OrientedDosage64`,
9–32-bit rows use the integer probability codes for the selected allele.
Rows with at most eight bits retain the usual `f32` ALT rounding before
widening to `f64` and, for REF rows, subtracting that value from two.

The engine requests `BinaryScore64` for both binary score-only and
approximate-Firth runs with host-decoded dosage. For every probability
width from 1 to 32 bits, Rust computes the selected allele dosage from
the integer codes and imputes missing values in `f64`. An eight-bit
row therefore follows the same double-precision path in every chunk.

The low-level `BinaryScore` and `OrientedDosage` requests retain their
original rounding rules. For rows with at most eight bits, `BinaryScore`
returns rounded ALT in a narrow chunk. In a mixed-width chunk it computes
REF as `2.0_f32 - alt` on flipped rows before widening. `OrientedDosage`
rounds the selected allele dosage to `f32` and widens it for mixed chunks.

Repeated opens also reuse the last successfully parsed immutable index within
the process when its estimated allocation is at most 256 MiB. This separate single-entry
cache shares metadata and offset arrays, retains one opened descriptor to
prevent inode reuse, and retains no mapping or genotype payload. Cache identity
uses device, inode, nanosecond change/modify times, and size from the newly
opened file; aliases of the same unchanged file can share an index. Every open
still validates its header and embedded sample block, maps its own file, and
checks both the opened descriptor and configured path before returning. Failed
parses are not cached. Larger indexes are used normally without retention;
cache entries live until replacement or process exit. Active readers retain
their own shared references independently of cache eviction. The 256 MiB
allocation budget includes shared index buffers, Arc reference counts, and
alignment padding; allocator overhead and the single entry's paths are
additional small allocations. It is not a process RSS bound.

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
