# Public API

## This crate owns

Sample, phenotype, covariate, prediction, and phenotype-group alignment.

## Public types

`InputError`, the opaque sample-identifier payload, phenotype-group load
request, aligned phenotype groups, chromosome prediction matrices,
`IndexedPredictionFileFingerprint` snapshots, and prediction errors.
Sample identity is the fixed, non-empty `(FID, IID)` pair;
it is not a configurable planning domain.

## Public functions

Load sample identifiers, align phenotype groups, and resolve LOCO paths.
Prediction sources expose post-resume use planning and move-only chromosome
matrices; file indexes and alignment recipes remain private.
`AlignedPhenotypeGroup::indexed_prediction_file_fingerprints` returns verified
snapshots in phenotype order. Each opaque snapshot exposes its configured
`path`, original `metadata`, and exact `content_sha256` through getters.
Consumers must recheck the supplied source identity before using a digest.

## This crate must not expose

BGEN decoding internals, output writing, JAX device handling, engine scheduler state, callback queues, or PyO3 classes.

## Performance constraints

Keep sample matrix ownership explicit. Index each selected LOCO file once per
canonical path, retaining its path, source sample count, source metadata,
whole-file SHA-256, and chromosome row offsets and raw-row digests after group
alignment is built. The whole-file digest covers every original byte, including
blank lines, CRLF/LF terminators, physical row order, and any final newline;
it is accumulated during indexing without a second file read. Identical
headers share one loader-only identifier index and one alignment recipe per
group; identity-aligned groups do not allocate an index vector. Device, inode,
nanosecond ctime and mtime, file size, and row digests guard deferred reads
against changes after indexing. Snapshot creation rechecks both the indexed
source and configured aliases, rejecting replacements and retargeted symlinks.
The digest describes the indexing read, not an atomic filesystem snapshot.
Metadata checks can miss concurrent in-place edits with indistinguishable
timestamps; deferred row digests still reject changed rows consumed by compute.
Callers must keep inputs unchanged during execution.
The required prediction-alignment fingerprint also binds the indexed
header, every normalized chromosome row digest, trait order, and the concrete
identity/index alignment recipe, without rereading a LOCO file. Resume planning
checks only chromosome blocks with pending output.
Oxford sample and REGENIE auxiliary formats use ASCII whitespace; their hot
scanners must not pay Unicode classification costs. Large transient sample-key
maps use a randomized high-throughput hasher, while persisted identity remains
the canonical SHA-256 fingerprint and never depends on map iteration or hashes.
The engine resolves the prediction list once; input consumes that borrowed
catalog rather than reparsing it for each group, and the same catalog drives
output-manifest fingerprints. The engine forwards verified snapshots to the
output cache; persisted file-fingerprint values and prediction-alignment
fingerprints remain unchanged for unchanged inputs.
The source then reads, parses, finite-validates, and aligns one chromosome
directly into its final trait-major matrix when the engine reaches it. The
final allocation transfers to the backend. Only repeated noncontiguous
chromosome blocks retain a counted matrix for clone fallback until the final
use. Every aligned group carries required sample-set, covariate-design,
phenotype-design, and prediction-alignment fingerprints. Each design digest
covers the names, dtype, shape and exact little-endian values used by compute.

Quantitative phenotype, covariate and LOCO tokens are parsed directly as
binary64. Binary traits retain binary32 rounding, overflow checks, phenotype
recoding and design fingerprints. The shared aligned buffers store both modes
as `Vec<f64>`. For binary traits the conversion from binary32 to f64 is exact.
Backends must preserve binary64 for quantitative traits and restore binary32
operands for binary traits.
Do not restore eager all-chromosome, raw-value, or per-trait aligned caches.
Return stable layouts without cross-crate JSON.

## Allowed downstream users

`g-engine` and the private root PyO3 `AssociationBackend` adapter. The adapter
consumes the input-owned chromosome prediction matrix directly without
invoking input services.
