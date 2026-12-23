# Native I/O

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft; development contract | Rust I/O and output runtime as of 2026-07-22 | Native runtime maintainers |

Native I/O owns the parts of the hot path that should not depend on Python
DataFrame libraries: BGEN decode, sample/covariate/phenotype alignment, chunk
delivery, output writing, manifest handling, and resume.

Integer boundary decisions for native I/O are maintained in
[Integer Policy](integer-policy.md) and [Integer Type Audit](integer-type-audit.md).

## Source Map

| Path | Responsibility |
| --- | --- |
| `crates/genotype/src/` | BGEN mmap/index/decode/preprocess and genotype source planning. |
| `crates/input/src/` | Sample, phenotype, covariate, prediction-list, and LOCO prediction alignment. |
| `crates/output/src/` | Parquet dataset parts, manifests, resume, and bounded writer sessions. |
| `crates/engine/src/` | Production coordination of input, genotype delivery, output, telemetry facts, and cleanup. |
| `src/binding/` | NumPy/Python adaptation at the JAX backend boundary; no I/O policy. |

## BGEN Contract

The supported public genotype input is Layout 2 BGEN, including uncompressed,
zlib, and BGEN v1.3 Zstandard variant blocks. Native code owns:

- index/open path;
- sample-count validation against identities loaded from the required Oxford
  `.sample` file;
- variant metadata;
- dosage decode;
- missing-value representation;
- cached no-missing diploid packed8 compatibility validation and fast paths;
- chunk delivery in variant-major shape.

Python/JAX kernels should receive already aligned dosage or validated packed8
chunks and metadata, not parse file formats.

For each decoded unphased eight-bit diploid dosage row with a nonempty
selection, validation covers all file samples. An invalid probability
sum in a sample excluded during alignment fails that row as well.
The [SIMD audit](simd-audit-2026-12-22.md) describes dispatch, integer
bounds, FP32 rounding and the distinction between dosage validation and
copying already validated packed8 data.

The GPU compatibility scan records one bit per source variant requiring
dosage. The reader stores a checksum of the source fingerprint and bitmap
alongside the bitmap. A cache miss or invalid entry triggers full validation.
For files with whole-second change timestamps, new entries require the same
two-second observation window as index admission. The bitmap is independent
of chunk size and sample selection. With `compute.mixed_genotype_delivery`
enabled, the engine may deliver compatible zlib chunks through raw DEFLATE
and decode the other chunks as dosage on the host. The reader checks each
compressed range during layout planning and again before packing. Each
nonempty member occupies a multiple of four bytes. Rust clears the final
word before copying the member so up to three padding bytes remain zero
when the host reuses a buffer.

For a full sample selection, the CUDA finalizer writes each pair of packed
probabilities together on even output addresses. Odd addresses and indexed
selections use separate byte stores. Adjacent bytes contribute to Adler-32
with weights that differ by one. The finalizer uses that identity to save
a multiplication while retaining the 64-bit weighted sum and all row checks.

The BGEN index publishes variant metadata only through the validated
`g-genotype-contracts` constructors. Store construction performs one-time,
linear, always-on validation of parallel columns, identifier offsets, UTF-8
boundaries, and dictionary codes. Chunk slicing then performs only constant-time range
validation. A parser-created invariant failure is surfaced as contextual
`BgenError::InvalidFormat`; there is no public unchecked metadata constructor.

Optional `.bgi` input is deliberately deferred. The current runtime must remain
fully functional without an external index; future support is tracked in the
[Roadmap](roadmap.md) and must retain exact BGEN/index identity validation.

### Packed8 output statistics

After materialization, Rust checks the device statuses and bounds on the
integer dosage totals. A bitwise OR across the status column detects any
error. Only on failure does Rust scan again to locate the first failing row
and report its original status. On x86-64 with AVX2, complete groups of eight rows
use two four-lane double-precision vectors to compute allele frequency and
INFO, including one validity byte per group. Valid totals fit exactly in
the 52-bit fraction used for conversion. The calculation keeps the scalar
order of the moment divisions and rounds to float32 only at output. The
scalar path handles unsupported CPUs, tails and the first group that fails
a bounds check, preserving the first offending row and error priority.

## Alignment Contract

Native alignment resolves:

- identities loaded from the required Oxford `.sample` file;
- phenotype and covariate rows;
- Step 1 prediction rows;
- fixed `(FID, IID)` identity matching;
- complete-case rows for phenotype/covariate data;
- per-phenotype or complete-case multi-phenotype grouping.

Changing alignment behavior is a public input contract change. Update
[Input Files](../public/input-files.md), tests, and parity expectations.

## Output Contract

Native output writes one result representation:

| Dataset | Directory | File names |
| --- | --- | --- |
| Parquet | `parts/` | `part_<first>[_<last>].parquet` |

Run directories also contain `run_manifest.json` and `effective_config.toml`.
The parts directory is the completed dataset; output does not require a
consolidation pass.

Output planning is read-only. The engine resolves every phenotype run path and
inspects any resume manifest before input preparation without creating output
directories. Directory and initial-manifest creation begins only during output
initialization, after the complete path plan, prepared inputs, and manifest
headers validate.

## Manifest And Resume Contract

`run_manifest.json` is the resume authority. Pre-release manifest schema version `0`
stores prepared-run fields, input fingerprints, and Parquet writer settings in
one canonical `execution_plan` object plus `execution_plan_hash`. Top-level
state is limited to schema and mutable lifecycle fields such as committed
chunks. The pre-release Parquet output schema is version `0`; `INFO` is nullable
when its expected-variance denominator is undefined.

Each compute group records a required fingerprint of its trait-major aligned
phenotype matrix, including phenotype names, shape, and float32 values. Resume
therefore rejects phenotype-value changes even if a source path changes between
input loading and manifest preparation.

Manifest construction records `association_backend.kind` from the
engine-resolved delivery format so resume and review tooling can distinguish
`jax_dosage`, `jax_packed8` and `jax_mixed`. The engine determines the format
from the full chromosome-aware chunk plan before filtering committed chunks.
A mixed resume requires the same explicit opt-in, including when only one
kind of pending chunk remains. A dosage resume keeps dosage delivery even
when the opt-in has since been enabled.

Resume always reconciles manifest chunk commits with files on disk. It reads
chunk commit metadata from Parquet footer metadata, compares every part to the
canonical output schema, and checks every commit against the current
chromosome-aware BGEN chunk plan. Parts without the current metadata are
rejected rather than reconstructed from result columns. BGEN compatibility is
bound to the exact opened file's device, inode, size, modification time, and
change time.

Compatibility validation must fail loudly on mismatched result-affecting inputs
or output schema assumptions.

## Testing

Native I/O changes usually need tests in:

- Rust unit tests under `crates/genotype/src/`, `crates/input/src/`, or `crates/output/src/`;
- integration or pipeline coverage in the owning Rust crate when backend delivery or writer sessions change.

Output contract changes also require [Output Files](../public/output-files.md)
and [Resume and Manifest](../public/resume-and-manifest.md) updates.
