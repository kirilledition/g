# Architecture limits in warm GPU scans

| Status | Applies to | Owner |
| --- | --- | --- |
| Experimental measurements | Warm GPU scans at `0ccbd977`, 2026-12-23 | Development maintainers |

This review covers REGENIE Step 2 on one GPU. It
distinguishes the first analysis of a file in a warm process from a second
analysis of the same genotypes. The latter can reuse work even when both
analyses have a hot compilation cache.

## Decision

Keep the Rust reader and writers, the JAX statistical reference and the CUDA
kernels. Change the lifetime of genotype preparation first. The current
interface hands off a freshly packed block before it can find out that the
decoded result already exists. This couples the rate of a repeated scan to
the cost of preparing the input again.

On a second analysis of the same 1KG input, the
[immutable block prototype](#avoiding-a-repeated-read-of-already-verified-bytes)
cut elapsed time by 34–61% relative to ordinary scans and by 23–43%
relative to the existing GPU cache. Reusing only the Rust buffers gave
no conclusive gain. The prototype requires a new ownership contract
before it can be used in production.

For an independent scan, the large GPU cost is DEFLATE. For repeated scans,
measure host preparation and delivery together with GPU reuse. For Firth,
the remaining question is which gaps between GPU commands can be removed
without changing correction decisions. These require different experiments.

## Measurement contract

- Base revision `55a4026b` with the binary score correction described below.
  The diagnostic Rust build is identified separately. Slurm node Landau,
  Tesla V100 PCIe 16 GiB, JAX 0.11.0 with x64 enabled, eight pinned physical
  CPU cores and four output writers. GPU preallocation was disabled.
- Private tmpfs copies of 1KG zlib BGEN and outputs, 2,504 samples, one
  phenotype, age and sex, LOCO predictions. Chromosome 10 contains 1,515,830
  variants in 93 blocks. Chromosome 22 contains 418,943 in 26. The nominal
  width is 16,384. Approximate Firth uses a 0.05 threshold, capacity 1,024
  and batches of 512 candidates.
- Time from native invocation through completed Parquet output in the same
  process. Exclude two warmups per arm, compilation, profiler runs, fixture
  construction and external validation. Check the compilation cache remains
  unchanged. Alternate the order of the two arms and rotate the phenotype
  order. Timings on a shared filesystem or a different GPU can differ.
- Tables give median elapsed times and the median of paired fractional
  time savings. Percentages can differ from the ratio of the two medians.
  Intervals are conservative two-sided 95% sign intervals for paired
  milliseconds saved. They describe variation within a series. No correction
  for multiple comparisons or host drift was applied.
- Check SHA-256 of the Parquet payload on every run and compare representative
  outputs field by field, including metadata, row order, schema, correction
  flags, finite masks, and decisions at 0.05 and 5e-8. Check completed manifests
  apart from invocation-specific configuration. Keep existing numerical
  tolerances. All timed arms matched the full-width reference byte for byte.

## Reusing decoded genotypes on the GPU

The existing opt-in `resident_packed8` context uses a 9 GiB payload budget
in this test. One process holds both arms. Every measured reuse hit all
93 or 26 blocks. Ordinary scans run outside the context. The cache retains
the full layout even where the ordinary quantitative path can use a compact
layout. The comparison includes that tradeoff.

| Chromosome | Mode | Ordinary ms | Resident ms | Time saved | Paired interval ms | Wins / 18 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Binary score | 452.67 | 432.98 | 5.80% | 0.86 to 48.38 | 14 |
| 10 | Firth | 645.93 | 460.33 | 28.09% | 157.70 to 193.72 | 17 |
| 10 | Quantitative | 435.73 | 405.27 | 6.20% | -14.24 to 56.73 | 11 |
| 22 | Binary score | 171.21 | 144.27 | 15.81% | 18.23 to 30.05 | 17 |
| 22 | Firth | 215.31 | 149.87 | 30.47% | 58.44 to 75.34 | 18 |
| 22 | Quantitative | 160.14 | 145.90 | 6.25% | 7.34 to 14.09 | 15 |

Jobs 108414 and 108416. The strongest effect is on Firth. There is no
clear benefit for quantitative chr10 in this series. Filling the cache
costs time and the results apply only to subsequent uses.

## What ran on the device

Jobs 108414 and 108416 also captured separate JAX traces. Job 108418
merged GPU intervals by timestamp. Span runs from the first to the last GPU
command. Busy time is the union of all kernel and copy intervals. Gap is the
remainder. Copy-only time counts overlapping copies once and excludes copies
overlapping a kernel. These are individual profiled scans. They cannot be
subtracted directly from the wall-clock medians.

| chr10 path | Span ms | Busy ms | Gap ms | Copy only ms | Sum of inflate kernels ms | H2D MB | D2H MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Binary score | 372.6 | 351.9 | 20.7 | 7.1 | 229.3 | 466.34 | 56.09 |
| Binary, resident | 368.8 | 83.3 | 285.5 | 3.3 | 0 | 0.05 | 25.94 |
| Firth | 619.0 | 441.4 | 177.6 | 13.9 | 229.8 | 466.34 | 56.09 |
| Firth, resident | 330.4 | 154.8 | 175.7 | 3.6 | 0 | 0.05 | 25.94 |
| Quantitative | 379.2 | 351.6 | 27.7 | 43.6 | 229.5 | 466.34 | 54.57 |
| Quantitative, resident | 421.0 | 53.4 | 367.6 | 3.2 | 0 | 0.05 | 24.42 |

**The traces show uploads of compressed data and returns of summary fields.**
The two probability bytes per sample alone would require 7.59 GB on chr10.
The ordinary binary and Firth traces have 192 host-to-device copies each.
Removing the 93 slab and 93 metadata uploads leaves six. Device-to-host
traffic includes statistics, statuses and result columns. In the binary
trace the 760 device-to-host copies total 56 MB. A single
`jax.device_get` on a result tree can transfer many array leaves. Grouping
some of those fields is worth testing if host dispatch is limiting.

Each ordinary chr10 trace contains 185 inflate kernels, each chr22 trace
51. The scheduled path splits a full block into 4,096 and 12,288 slots.
The time occupied exclusively by inflate on chr10 was 186–212 ms. Even
removing all inflate work leaves long gaps in the resident traces. That is
why 229 ms of summed kernels does not imply 229 ms of user-visible savings.

## What remains if all block answers are ready

Job 108410 first collected actual host results once per mode on a private,
fixed chr10 input. It then alternated a real run with a diagnostic that
returned the same precomputed results in block order. Rust still prepared
the input, called the three Python callbacks, scheduled and validated the
blocks and wrote Parquet. Per-block uploads, decoding, statistical compute
and result transfers were skipped. Group and chromosome setup still ran.

| Mode | Real ms | Replayed answers ms | Median paired difference ms |
| --- | ---: | ---: | ---: |
| Binary score | 429.13 | 248.52 | 184.92 |
| Firth | 629.54 | 252.98 | 374.08 |
| Quantitative | 388.47 | 244.67 | 149.71 |

Each row has 12 pairs. Replay cannot analyze new data. It measures how
much elapsed time remains under this intervention, including contention
and overlap. Even eliminating essentially every device operation per block
left around a quarter of a second. At these medians, a twofold improvement
for both score modes would have to change work still present in replay or
its scheduling. Replay is neither a hard lower bound nor an estimate of
Python overhead.

## The cost of preparing the same source again

A separate diagnostic build (job 108415) retained the packed Rust slabs
and the scheduling metadata in memory. It keyed them by the exact shared
variant index allocation, range and slab width. The input was an immutable
private file, all invocations were sequential, and each arm used the same
binary. A change of index allocation discarded the prepared blocks.
The hot runs asserted no additional cache fills. This prototype has no
production eviction policy and was kept out of the shipped reader.

Job 108419 used four arms in a balanced order, 16 trials of each per mode
on chr10. “Host” reused the Rust buffers but still uploaded and decompressed.
“GPU” used the existing resident cache after normal Rust packing. “Both”
combined the two and still compared the compressed bytes on every lookup.

| Mode | Ordinary ms | Host ms | GPU ms | Both ms | Both vs ordinary | Both vs GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Binary score | 433.14 | 447.51 | 386.26 | 314.64 | 26.62% | 16.94% |
| Firth | 637.15 | 626.26 | 430.75 | 356.23 | 43.28% | 9.55% |
| Quantitative | 388.60 | 380.03 | 366.51 | 312.21 | 19.68% | 15.10% |

The intervals for host reuse alone all cross zero. Once the decoded data
were resident, adding host reuse saved 44–87 ms for binary score, 6–84 ms
for Firth and 34–71 ms for quantitative in the paired intervals. The
ordinary quantitative arm had one 48.14 second outlier. With that whole
matched set removed, the combined saving falls from 19.68% to 18.80%
and all 15 remaining comparisons favor combined reuse. The cause of the
pause is unknown.

### Avoiding a repeated read of already verified bytes

Jobs 108421 and 108425 replaced the host-only arm with a lookup by
immutable block identity. This experiment keeps both non-writeable
views and their owner alive. It scopes reuse to the same device, shape,
selection, width and source allocation. The first successful identity binding uses
the ordinary comparison and a validated decoded entry. Each
subsequent trial asserts the expected count of identity hits, no new
preparation, no stale device arrays and the same output hash. Only genotype
data are reused. Each trial recalculates associations and writes all rows.

| Chromosome | Mode | Ordinary ms | GPU ms | Both ms | Identity ms | Identity vs ordinary | Paired interval ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | Binary score | 425.28 | 348.99 | 319.06 | 207.62 | 50.91% | 209.10 to 224.89 |
| 10 | Firth | 636.85 | 378.07 | 356.99 | 242.95 | 61.45% | 379.38 to 398.83 |
| 10 | Quantitative | 388.01 | 347.19 | 301.79 | 200.39 | 48.26% | 177.53 to 192.47 |
| 22 | Binary score | 170.47 | 158.10 | 134.28 | 113.07 | 35.00% | 55.48 to 65.75 |
| 22 | Firth | 224.11 | 163.37 | 149.80 | 124.96 | 44.09% | 96.13 to 108.28 |
| 22 | Quantitative | 165.53 | 153.81 | 135.05 | 109.88 | 34.23% | 47.82 to 65.36 |

The identity arm won all 96 paired comparisons with ordinary scans and
all 96 with the existing GPU cache. Against that cache, median paired
savings were 36–43% on chr10 and 23–31% on chr22. Against the combined
cache still checking bytes, it saved a median of 103–109 ms and 23–25 ms
respectively. This difference includes metadata copying, hashing and
comparison, compressed prefix comparison, Python work and scheduling
effects. It cannot be attributed to a single memory operation.

The prototype changes host preparation as well as GPU work, so it can
finish faster than the replay experiment. Sampled peak GPU process memory
was 8,858 MiB on chr10 and 4,762 MiB on chr22. These are results for one
unchanging source per process, with the first population and verification
outside timing. It would be incorrect to reuse the shortcut on mutable
arrays or across independently opened inputs without a lifetime contract.

The [individual warm timings](gpu-architecture-2026-12-23.csv) contain
one row per job, mode and matched round. Empty fields denote arms that
were absent. The modes are binary score (`bt`), approximate Firth
(`firth`) and quantitative (`qt`). For any paired saving use
`100 × (baseline_ms - candidate_ms) / baseline_ms` per row, then take
the median within that job and mode. Keep jobs separate. For the sign
interval sort the differences in milliseconds and use the fifth smallest
and fifth largest of 18, or the fourth smallest and fourth largest of 16.

## Which boundaries to change

| Priority | Boundary | Change and falsification test |
| --- | --- | --- |
| 1, repeated analysis | Rust reader → per-block Python transfer | Bind immutable input, scheduling metadata and validated device arrays to a reusable analysis session. Check total time for one, two, four and eight scans including admission, validation, evictions and cleanup. |
| 1, independent analysis | Rust packing → nvCOMP | Test a two-block pipeline with prefetch and explicit readiness. Compare time to completed output and GPU gaps. Drop the design if it merely moves the same work between streams. |
| 2, Firth | Candidate count and correction scheduling | Attribute small host reads to control flow or output. Try device-side decisions or one bounded native invocation only where a wait blocks new work. Gate on convergence, failure and capacity decisions. |
| 3, many phenotypes | Per-group delivery → per-source delivery | Decode a block once and feed eligible mask groups while prefetching the next. Test identical and distinct masks separately, with missing data, resume and partial output. |
| Conditional | Result transfer → Rust writers | Try pooling an owned output buffer or grouping equal-dtype fields. Require evidence of materialization or writer backpressure in the critical path. |
| Defer | Full JAX replacement, assembly and new precision modes | Compare a narrow replacement to the same reference on continuous and nearly constant inputs first. Kernel time alone is insufficient. |

### Source lifetime and memory

`crates/genotype/src/bgen/raw_deflate.rs` validates the range, strips framing,
aligns and copies each member. `raw_deflate/schedule.rs` then identifies
repeats by exact byte comparison and orders slots by compressed length.
The slab shape follows the maximum planned block size. The current
`src/g/backend/packed8_cache.py` key serializes the metadata, then checks
the entire used slab prefix on a possible hit. These checks are essential
for caller-owned buffers. Identical metadata can describe different input.

A reusable source should own an immutable snapshot with explicit invalidation
on file change. Tie blocks to the verified index generation, variant range,
sample order and selection, device, layout, precision and padded width.
Validate descriptors, checksums and integer results before publishing a
hit. Protect array lifetimes across asynchronous use, and keep donated
operands separate. Invalidate on failed validation, buffer deletion or
session close. Names, offsets, addresses and Adler-32 alone cannot establish
identity. Keep ordinary streaming for uncertain ownership, indexed selections
outside the supported contract, and cache misses.

The current resident payload is approximately `(2N + 29) × V_padded` bytes
for N selected samples. It occupied 7.15 GiB on chr10 and 2.00 GiB on chr22.
Device process memory sampled every 200 ms peaked at 8,994 and 4,898 MiB
respectively in jobs 108414 and 108416. Sampling can miss short peaks.
The 9 GiB budget excludes temporary arrays, library scratch and the allocator.
At 500,000 selected samples one 16,384-row block of pairs alone is 15.26 GiB.
This design needs a bounded working set and tested block sizes on a 16 GiB
card. A new score width also requires its own numerical acceptance test.

For preconversion, measure preparation cost P and subsequent time R against
ordinary warm time T. It pays off after more than `P / (T - R)` scans if
R is below T and preparation is a separate pass. If the first run builds
the cache while doing the real analysis, use only its extra cost as P and
count subsequent scans. A changed file or incompatible selection resets this
calculation. [BGEN Layout 2](https://www.chg.ox.ac.uk/~gav/bgen_format/spec/latest.html)
encodes genotype data per variant. A private prepared representation is an
optional reuse mechanism with its own storage and validation costs.

### Transfer, synchronization and compute

The native runner releases the GIL around execution. Its ordinary scheduler
has a producer, compute worker and materializer, with bounded queues.
`src/binding/engine.rs` attaches to Python for transfer, compute and
materialization. That is at least 279 callback entries over 93 blocks.
`src/binding/engine/array_conversion.rs` borrows read-only NumPy views
tied to a Rust owner. Results are copied to owned Rust vectors for
asynchronous consumption. Removing a forwarding function that leaves
these operations intact has no demonstrated payoff.

Instrument timestamps before and after interpreter attachment, queue
send and receive, source preparation, transfer dispatch, device readiness,
materialization and writer submission. Match the block and stream IDs.
[JAX dispatch is asynchronous](https://docs.jax.dev/en/latest/async_dispatch.html).
A gap cannot be assigned to the GIL from a GPU timeline alone. A waiting
host thread may overlap work on the device or in another thread.

Keep the consumer wait in `CompressedUpload.decode` until an explicit
ordering mechanism passes repeated scans. An earlier unguarded build had
three decode failures in 110 warm Firth runs (job 107665). The precise
cause was unresolved. A candidate can use the
[stream passed to a JAX GPU FFI handler](https://docs.jax.dev/en/latest/ffi.html)
with readiness events and bounded [pinned staging buffers](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#pinned-memory).
Retain buffers until their final consumer finishes. Test both repeated
and changing input, tail blocks, error propagation and cancellation.

Firth on chr10 showed 489 device-to-host transfers of at most four bytes,
compared with 13 for binary score and one for quantitative. These are
transfer counts. They do not identify which calls block.
The correction modules
identified by `static_capacity` accounted for 76.4 ms of summed kernels.
Host dispatch or transpose events overlapped 54.8 of the 177.6 ms of GPU
gaps. The rest requires attribution. The approximate Firth pseudo-step
already uses CUDA for 64 and 129–16,384 samples where the reduction tree
is supported. Preserve all other solver paths. Test a fixed-capacity
[CUDA Graph](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
only after measuring launch stalls and checking what XLA already captures.
Repeated launch setup is the target. Graph capture cannot eliminate DEFLATE.

Do not budget for a hardware decompression engine on the test GPU.
[NVIDIA documents the supported devices and formats](https://docs.nvidia.com/cuda/nvcomp/decompression_engine_faq.html).
For one-pass workloads, prioritize measured overlap of the existing nvCOMP
path. A replacement decoder would also have to preserve malformed-input
handling, output order and per-logical-row validation.

### Legacy routing with workload-specific consequences

- In `crates/engine/src/run.rs` compatible groups can share work, but
  sharing a decoded source between distinct masks is restricted to pairs
  of quantitative GPU groups. The 128 MiB retained source cap admits
  at most 4,094 source samples at width 16,384. A separate 64 MiB state
  cap applies. The current tile drains work before releasing the shared
  block. A [previous multi-mask experiment](performance-review-2026-09-25.md)
  halved decode launches and slowed the eight-mask run by 12.51% before
  overlap was improved. The subsequent comparison saved 10.11%. These
  historical numbers apply to that multi-group workload only.
- The default `mixed_genotype_delivery = false` permits whole-file dosage
  fallback when one variant is incompatible. The existing opt-in route
  preserves compressed delivery for compatible blocks. Benchmark real
  mixtures before widening it. Keep the resumed manifest's format and
  compare statistics on the exceptional blocks separately.
- Output casts in `src/g/backend/materialization.py` select the requested
  fields and output dtypes for tails or active trait subsets. A source-level
  cast may be folded away. Check the lowered program and transfer sizes
  before changing precision or claiming savings from deleting a cast.

## Numerical limit discovered during the review

In `55a4026b` a compact binary path could change row acceptance. The
regression affected binary score without Firth. The fix in `0ccbd977`
retains the previous logical width and separate compilation boundaries.
Only the quantitative backend opts into compact scoring. Full-width
binary scoring still benefits from duplicate-aware decompression.

Jobs 108402 and 108405 used one legal zlib BGEN block with 2,504 diploid
samples. Construct dosage numerators with backgrounds
`0,1,2,64,127,128,252,254,255,256,258,383,446,507,509,510`.
Add each step in `0,1,2,4,16,64,127,255` for backgrounds up to 255 and
subtract it otherwise. Change the last 1, 5, 64 or 65 samples. For each
numerator d, set the two stored bytes to `divmod(510 - d, 2)`. Repeat
each of the 512 scenarios seven times, then add 12,800 distinct controls.
The schedule held 13,264 physical payloads. A representative failure
had 2,503 samples at 127/255 and one at 128/255.

| Compared with ordinary full width | Changed status and finite masks | Additional finite CHISQ outside tolerance |
| --- | ---: | ---: |
| Binary, width 13,312 | 245 | 399 |
| Binary, width 13,312 without outer JIT | 245 | 399 |
| Binary, width 16,384 with combined JIT | 56 | 252 |
| Quantitative, width 13,312 | 0 | 0 |

The 245 rows represent 35 distinct scenarios. No significance decisions
at 0.05 or 5e-8 changed. Some estimates switched between finite and
missing, which independently violates the contract. Projection subtracts
nearly equal terms in `src/g/compute/regenie2_binary/score.py`. This can
amplify changes in rounding. The panel establishes a discrepancy against
the existing implementation. It cannot determine population frequency,
which instruction changed the reduction, or which estimate is closest to
a high-precision oracle.

Job 108412 repeated the panel in both orders after the fix. Both binary
and quantitative outputs matched the ordinary full-width hashes. The
routing test in `tests/test_compact_packed8.py` includes the observed
13,264-slot case and the 13,312-slot boundary. Job 108417 separately
passed three GPU comparisons with REGENIE v4.1 and three scheduled packed8 tests.
