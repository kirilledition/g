# Packed8 CUDA kernel provenance

`packed8_kernel.cu` is the maintained source for the embedded
`packed8_kernel.compute_70.ptx` artifact. The frozen files have these hashes:

- source: `sha256:8e5a8951b3cbd19d78783f97124ab47b663df531ea506ef22b7a03a634c3bb2a`
- PTX: `sha256:0f0bc8dfa9edf185082b3c777a211626bbaf61c5da47231be632ce05e77a4c32`

The crate build verifies both hashes before embedding the PTX. A source or PTX
change therefore requires an explicit provenance-hash update after regeneration
and review.

The PTX was generated twice reproducibly with CUDA NVRTC 12.2.140 for
`compute_70`; it declares PTX ISA 8.2 and target `sm_70`. NVRTC is a generation
tool only and is not a build-time or runtime dependency of this crate. Native
initialization requires CUDA driver API version 12020 or newer because the
embedded artifact uses the CUDA 12.2 PTX ISA.

Linear and binary score-only scans use `g.bgen.packed8_moments_deflate.v1`.
Its four outputs are probability pairs, exact dosage sums, exact dosage-square
sums, and validation statuses. The `finalize_packed8_moments` specialization
omits the two sparse counters at compile time, including their reductions and
stores. Firth keeps the six outputs of `g.bgen.packed8_deflate.v2`, which
inserts zero counts and homozygous-alternate counts before the statuses.
Both paths derive floating-point means in Python from the same integer totals.
The separate target names keep cached executables tied to their result layouts.

Slurm job 107839 generated the same PTX twice with NVRTC 12.2.140 and
`--gpu-architecture=compute_70 --std=c++17`. CUDA 12.9 `ptxas -arch=sm_70 -v`
reports 40 registers and 296 bytes of shared memory for the four-output kernel,
40 registers and 360 bytes for the six-output kernel, and 40 registers and 168
bytes for the source-only kernel. No kernel spills registers or uses a stack
frame.

Aligned identity outputs use one little-endian 16-bit store for a pair of
probabilities. Misaligned buffers and indexed output keep byte stores.
The two adjacent Adler-32 weights differ by one, so one product and one
subtraction suffice for their combined contribution. The final inter-warp
reduction combines eight partials with shuffle distances 4, 2 and 1.

All three FFI targets accept a row-major `uint32` metadata matrix. With three
columns, offset, compressed length, and Adler-32 share the logical row order.
With four columns, offset and compressed length follow the physical nvCOMP
batch order. Adler-32 and the zero-based index of the corresponding physical
row follow the original logical order. Each physical row has its own output
slot in the inflated slab. Each finalizer block owns one logical result row.
Padding returns before reading metadata. A physical index outside the batch
produces `STATUS_DESCRIPTOR` and neutral outputs before any mapped read.
Valid indices select the descriptor status, nvCOMP status, inflated size, and
inflated bytes. Even repeated indices only share reads. The existing row
validation barrier also publishes the physical index within the block.

Each invocation owns one workspace for descriptors, inflated rows, statuses
and nvCOMP temporary storage. Devices with CUDA memory pools enqueue
`cuMemAllocAsync`, the three processing stages and `cuMemFreeAsync` on the
same XLA stream. Devices without pool support use `cuMemAlloc` and
`cuMemFree`. The owner retains the original allocation across alignment and
releases it on exceptional exits. No pointer is retained for future calls.

The inflated slab and each output slot start on a 128-byte boundary. The
physical stride rounds the row length plus 32 guard bytes up to the next
multiple of 128. For 2,504 samples the logical length is 7,522 bytes, and
the stride is 7,680 bytes. This separates adjacent nvCOMP output buffers.
Only output addresses use the stride. The nvCOMP buffer capacities, temporary
storage query, exact length checks, and Adler-32 weights use the logical length.
The finalizer never reads the padding.

Only the four-output specialization unrolls the sample loop twice. The
sparse-count and source-only specializations disable automatic unrolling.
In V100 tests, unrolling twice improved the moments-only kernel but slowed
the sparse-count kernel.

The source-only target `g.bgen.packed8_source_deflate.v1` returns just full-source
probability pairs and validation statuses. Its finalizer specializes the same
row validation code at compile time, omitting moment and count accumulation,
reductions, and stores while preserving Adler-32, descriptor, length, ploidy,
header, and probability validation. The host handler enforces identity source
selection. Group selection computes its own private statistics afterward.

The finalizer partitions every BGEN row byte exactly once among the CUDA
threads, computes Adler-32 from unreduced integer byte and weighted-byte sums,
and reduces those sums and the packed8 statistics through warp shuffles. An
identity sample selection emits probabilities and accumulates statistics during
that same source pass; other selection modes retain the indexed gather pass.
The private FFI rejects source sample counts above 126,789,562, the largest
count for which the unreduced Adler weighted sum is proven to fit in `uint64_t`
for a `3 * sample_count + 10` byte packed8 row.

The private FFI accepts compressed bytes only from `g-genotype`'s trusted
packed8 transport. That transport is selected after the exact-source
compatibility scan has successfully decompressed and validated every member;
the read session retains the matching source identity so the BGEN cannot be
substituted during delivery. The device descriptor kernel still treats offsets,
sizes, and alignment as adversarial: it checks them before pointer formation
and redirects invalid metadata to a known-valid aligned empty-DEFLATE sentinel.
Arbitrary compressed bytes must not be passed directly to nvCOMP because its
API does not guarantee memory safety for corrupt streams.

Loaded modules are cached by CUDA context for the process lifetime. This relies
on JAX's process-long CUDA contexts; destroying a context and reusing its handle
within the same process is outside the supported lifecycle.

The compressed decoder was execution-validated on a V100 with the R535 driver
against nvCOMP 5.3 in SLURM job 45171 and the official
`nvidia-libnvcomp-cu12==5.2.0.13` package in job 45172. Both runs matched the
CPU reference for identity, contiguous, and nonmonotonic indexed selection,
integer summaries, Adler-32 error reporting, and neutral compute-tail rows.

The hardened descriptor and row gates were execution-validated in SLURM job
45216 against nvCOMP 5.2.0.13 and 5.3.0.16. The standalone
proof covered identity and nonmonotonic indexed selection, compute-tail rows,
out-of-range and misaligned offsets, zero-length members, valid short output,
an injected nvCOMP failure status, and full-length Adler corruption. Invalid or
short rows produced neutral outputs without being read by the finalizer.

The original seven-result FFI was execution-validated in SLURM job 45263.
Full and partial 16,384-variant batches matched the canonical host decoder
bit-for-bit for probability bytes, integer summaries, status values, neutral
compute-tail rows, and genotype means.

An earlier fused finalizer PTX was execution-validated on a V100 in SLURM
jobs 45291 and 45293. The production-path diagnostic matched canonical host
inputs, decoded dosage, score results, and full approximate-Firth results
bit-for-bit. The direct FFI diagnostic covered full and tail batches,
contiguous and nonmonotonic indexed selections, an out-of-range selected index,
Adler-32 corruption, and an invalid descriptor; valid results matched exactly,
and error rows retained their established status and neutral-output contracts.


The six-result and source-only handlers were qualified on Landau V100 in SLURM
job 52101. Full (16,384 variants) and tail (9,343 logical variants) batches,
identity, contiguous, duplicate indexed, and invalid indexed selections matched
the prior decoder exactly for every retained field. The source specialization
matched probability bytes and statuses for every row gate, header/ploidy/pair
failure, Adler failure, and neutral tail. A resident diagnostic passed null
statistic pointers and injected nvCOMP failure statuses without accesses.

CUDA 12.9 `ptxas` reports 40 registers and 360 bytes of shared memory for the
association finalizer, and 43 registers and 168 bytes for the source finalizer;
both have no stack frame or spills. The warmed full-FFI stage measured 6.385 ms
for both association ABIs and 6.308 ms for source-only decoding in this campaign.
These stage measurements do not establish a whole-application speedup.

SLURM job 52114 screened source-only blocks of 64, 128, 256, and 512 threads
against full/tail 2,504-sample batches and a 100,000-sample batch. Every variant
preserved exact probabilities and statuses, including injected row gates. The
128-thread variant improved the full/tail resident finalizer but regressed the
large cohort; 512 threads reversed that tradeoff. The maintained source retains
256 threads to avoid an unsupported sample-count-dependent launch policy.
