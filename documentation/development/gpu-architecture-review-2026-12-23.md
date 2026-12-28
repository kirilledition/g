# Architecture limits in warm GPU scans

| Status | Applies to | Owner |
| --- | --- | --- |
| Experimental measurements | Warm GPU scans at `0ccbd977`, 2026-12-23 | Development maintainers |

This review covers REGENIE Step 2 on one GPU. It
distinguishes the first analysis of a file in a warm process from a second
analysis of the same genotypes. The latter can reuse work even when both
analyses have a hot compilation cache.

The original review describes the pre-change engine. See
[implementation results](#implementation-results) for the subsequent
production changes, independent experiments and controls. The
[upload study](#overlapping-upload-checks-with-firth-computation) evaluates
the remaining Firth transfer stalls after those changes. The
[resident cache follow-up](#deferred-decoding-for-the-resident-cache)
covers faster first fills and sequential source reuse across sample masks.
See [reuse of validated statistics](#reuse-of-validated-statistics) for
the subsequent first-hit measurements and [Parquet writers and resident Arrow columns](#parquet-writers-and-resident-arrow-columns)
for the warm output study. The [private CUDA workspace pool](#private-cuda-workspace-pool)
targets repeated allocation costs in scans that still need decompression.
The [native Firth upload study](#native-firth-uploads) examines Python
scheduling during the transfer of the compressed input. The
[verification study](#concurrent-native-library-verification) investigates
the occasional multi-second stalls seen with both upload paths.
The [nvCOMP overlap experiment](#overlapping-nvcomp-and-association-on-a-v100)
measures concurrent decompression and association across all three modes.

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

## Implementation results

The follow-up starts at `65fc13a6`. The hardware, inputs, 16,384-variant
blocks and completed-output timing boundary are as described above. Each
comparison uses the same GPU for both arms. Other Slurm jobs sometimes
used the second GPU. Paired savings are positive for less time. Keep
warmup, trace and cold compilation times out of the tables. The
[per-run observations](gpu-implementation-2026-12-23.csv) contain
milliseconds, ordered by job and arm. In paired experiments match the
observation and mode within one job and chromosome. `adopted` denotes
the control. For the group experiment the numeric prefix denotes
process order. Repetitions in a process share the same compilation
and allocation history.

### Approximate Firth

With CUDA components, capacity 1,024 and batches of 512, 85 of 93
chr10 blocks could send one nonempty dense and one nonempty compact
batch straight to their solvers. One selector replaced four decisions
for those blocks. A separate XPlane capture counted 372 versus 117
correction transfers to the host. The counts of Newton, dense pseudo-step
and compact pseudo-step kernels were unchanged. This changes scheduling
only. The solver, precision, stopping conditions and correction criteria
are unchanged.

In job 108477 the full native scan fell from 665.68 to 620.26 ms
over 48 alternating pairs. The paired median saving was 46.06 ms
(6.96%, sign interval 30.70 to 56.13 ms). The new path won 39 pairs.
Replaying the correction phase of 24 captured blocks reduced the median
from 22.35 to 17.09 ms across 32 pairs. This smaller workload excludes
scoring and input delivery.

All 1,515,830 rows and 62,875 corrections matched, with zero failures
and byte-identical Parquet. An additional 412 comparisons on the GPU
covered 64 and 65 carriers, empty, partial and overflowing plans, failed
null fits, multiple traits, three batches and both standard error settings.
The test in `tests/test_regenie2_binary_pipeline.py` covers interleaved
streams that fill, partially fill or exceed a batch.

### Separate packing thread

The experimental Rust worker packed one future block while the producer
delivered the current one. Job 108503 used 24 alternating pairs per cell.
All 288 outputs matched their reference hashes. Only the Firth result
on chr10 excluded zero and it was a slowdown. Keep the existing producer.

| Chromosome | Mode | Median saved ms | 95% sign interval ms |
| --- | --- | ---: | ---: |
| 10 | Binary score | 3.51 | -12.25 to 19.14 |
| 10 | Firth | -9.71 | -21.79 to -4.30 |
| 10 | Quantitative | 0.71 | -8.92 to 21.03 |
| 22 | Binary score | -3.51 | -5.47 to 0.89 |
| 22 | Firth | -1.31 | -8.10 to 4.89 |
| 22 | Quantitative | -0.50 | -9.72 to 5.70 |

### Binding and output costs

In job 108488 the diagnostic build recorded Rust and Python activity
alongside a separate XPlane capture of each chr10 mode. The overlap
of compute-side binding work and relevant waits in adjacent workers
with GPU idle intervals was 0.13 ms for binary score, 0.12 ms for
quantitative and 6.61 ms for Firth. The corresponding GPU gaps were
18.59, 25.65 and 189.85 ms. Waiting to enqueue writes took less than
0.1 ms in each mode. Completion of the writer pool took a further
13–18 ms. The measurements do not justify replacing PyO3 or the writers.

In Firth, 71.92 ms of the 80.71 ms of GPU gaps while waiting for the
current upload also overlapped the Python transfer of the following
block. This correlation alone cannot predict the gain from changing
the upload buffers. Across 12 pairs per mode, the instrumented Firth
build itself was 19.54 ms faster in the median. Treat these diagnostic
durations as attribution clues only.

### Ordinary single-group control

Jobs 108519 and 108520 compared the baseline and the combined input
session and Firth changes. They used two separate processes, empty JAX
compilation caches at process start and two warmup rounds per mode.
No resident cache was active. The later multi-mask change takes the
same ordinary path for one group. These runs provide no evidence of a
speedup in the ordinary score-only or quantitative paths. The chr10
intervals for these controls also allow a slowdown.

| Chromosome | Mode | Baseline ms | Changed ms | Paired saving | 95% sign interval ms | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Binary score | 446.24 | 460.23 | -4.56% | -35.92 to 11.44 | 7/18 |
| 10 | Firth | 658.16 | 613.95 | 7.84% | 17.88 to 75.36 | 17/18 |
| 10 | Quantitative | 422.60 | 442.00 | -2.05% | -55.92 to 20.34 | 6/18 |
| 22 | Binary score | 175.93 | 176.46 | -1.00% | -4.50 to 1.52 | 9/20 |
| 22 | Firth | 221.62 | 204.16 | 6.57% | 11.01 to 22.40 | 19/20 |
| 22 | Quantitative | 160.77 | 167.06 | -0.59% | -15.83 to 10.54 | 10/20 |

The chr10 hashes agreed across builds for all three modes. On chr22,
the quantitative results matched exactly. In both binary modes the
independently compiled runs differed by at most 0.00000164 in BETA,
0.00000123 in SE, 0.00001264 in CHISQ and 0.00000364 in LOG10P.
These are within the existing limits. All 418,943 rows agreed on
metadata, order, finite masks, flags and decisions at 0.05 and 5e-8.
There were 17,938 Firth corrections and zero failures in both arms.

### Different sample masks within one run

The earlier engine shared input only between pairs of quantitative
groups. The candidate shares one immutable decoded block across at most
eight eligible groups in all three modes. Each consumer selects its own
samples and computes private statistics. If only one group still needs
a particular block after resume, it uses the ordinary transfer path.
See [admission limits](../public/performance-guide.md#share-a-decoded-block-across-different-sample-masks)
for the source, state and private payload budgets.

The first comparison, job 108490, used a single baseline process followed
by a single trial process, each running the cases in the same order on
chr22. Every case discarded its first scan. The standard eight masks
each selected 2,379 samples. The heterogeneous masks selected 2,379,
2,254, 2,129 and 2,004 samples twice each. There were five hot calls per
arm and three for the heterogeneous case. No hot call added a compilation
cache entry.

| Workload | Earlier median ms | Shared median ms |
| --- | ---: | ---: |
| Quantitative, eight masks | 1,449.30 | 736.51 |
| Binary score, eight masks | 1,106.26 | 771.88 |
| Firth, eight masks | 1,583.70 | 1,050.37 |
| Quantitative, heterogeneous masks | 1,457.13 | 824.68 |
| Quantitative, one mask | 190.23 | 229.85 |

All 149 phenotype comparisons over 23 hot pairs passed bit for bit
(job 108512). A separate GPU check covered 12 combinations of mode
and selection, including malformed rows, padding and duplicate slots.
Cumulative peak live JAX allocation rose from 699 to 2,075 MB, excluding
external device allocations. The last case ran through the same
single-group path on both sides. It was slower after the preceding
multi-group runs. This sequence cannot separate the effect of process
history from the change in delivery.

Job 108523 repeated each case in four fresh processes in baseline, trial,
trial, baseline order. Each process discarded one full warmup. Use the
mean of the two within-process medians on each side. The two adjacent
comparisons also check the direction of change after reversing the order.

| Workload | Earlier ms | Trial ms | Decision |
| --- | ---: | ---: | --- |
| Quantitative, eight masks | 1,434.11 | 761.29 | Allow up to eight masks within budget |
| Quantitative, two masks | 421.85 | 422.69 | Preserve previous two-group behavior |
| Binary score, eight masks | 1,051.58 | 774.70 | Allow eight consumers with identical pending ranges |
| Binary score, two masks | 320.35 | 444.71 | Stream groups independently |
| Firth, eight masks | 1,646.86 | 1,066.63 | Reject concurrent correction |
| Firth, two masks | 444.68 | 518.92 | Stream groups independently |

Both eight-mask quantitative and binary score comparisons passed all
120 phenotype checks per mode (jobs 108539 and 108541). The eight-mask
Firth trial failed one of 120 checks (job 108545). In the third hot scan
of the second trial process, phenotype 03 had 11 successful corrections
turn into failures. All four reported statistics became missing. The block
starting at 245,760 contained 706 corrections, 523 compact and 183 dense.
The affected variants were exactly zero-based compact ranks 512–522.
The rest of the block, including 15,678 score-only results, matched.
The positions agree with losing a second compact batch, but do not
identify the failing operation. This trial used the original Firth
implementation, before the independent dispatch change. A compact
stream of 523 candidates also exceeds the new paired path's limit.

The shipping policy excludes group sharing for approximate Firth, even
where it appeared faster. Binary score uses sharing only for a complete
eight-group tile within budget. A partial resume that changes which
binary groups require a block uses ordinary delivery for that tile.
A fully completed group never opens a new device session.

### Compilation controls

On chr10 the original and changed binaries each produced two distinct
binary-score hashes across independent fresh compilations (job 108531).
Repeat scans of each executable were stable. Swapping only the compiled
packed8 score entry in private copies of the JAX cache reproduced the
change in both directions. In the corresponding optimized HLO the
cuBLASLt algorithm for the float32 product of shapes 16,384 × 2,504
and 2,504 × 4 differed, along with a fingerprint. The Firth control also
changed when recompiling that score alone. The largest CHISQ differences
were 0.000829 for score and 0.000122 for Firth. All 1,515,830 rows
preserved the existing tolerances, finite masks and threshold decisions.
The quantitative hashes were identical. This localizes the observed
chr10 variation. The chr22 experiment did not inspect HLO.

### Prepared input reuse

Jobs 108532 and 108533 used the same binary and compiled programs
for the ordinary and resident arms, alternating the order within one
process. Both arms include the dispatch improvement. The optional
[resident scope](../public/performance-guide.md#reuse-decoded-batches-across-python-calls)
allowed 9 GiB of array payloads. Each measured hit skipped native
packing, device upload of the genotype slab and inflation. Each call
still fit the requested model and wrote its own output.

| Chromosome | Mode | Ordinary ms | Prepared ms | Paired saving | 95% sign interval ms | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Binary score | 471.92 | 237.48 | 50.04% | 183.28 to 245.91 | 15/16 |
| 10 | Firth | 608.95 | 250.15 | 59.19% | 330.34 to 392.34 | 16/16 |
| 10 | Quantitative | 437.00 | 235.19 | 47.63% | 180.47 to 236.21 | 16/16 |
| 22 | Binary score | 182.76 | 116.86 | 37.60% | 55.94 to 77.82 | 18/18 |
| 22 | Firth | 214.93 | 128.40 | 38.93% | 68.32 to 94.84 | 18/18 |
| 22 | Quantitative | 174.82 | 113.73 | 36.88% | 58.86 to 66.74 | 18/18 |

All 102 pairs matched the corresponding historical Parquet hashes using
copies of the same JAX compilation cache. All 93 or 26 blocks hit before
packing. The retained arrays occupied 7,674,937,344 and 2,145,681,408
bytes. Process memory sampled by nvidia-smi every 200 ms peaked at
8,994 MiB and 4,898 MiB respectively. These observations can miss short
peaks and do not bound memory for different sample counts or solver plans.

Job 108563 read separate XPlane captures. Across the three chr10 modes,
host-to-device traffic fell from 466.34 MB to 0.05 MB per scan and
nvCOMP kernel calls fell from 185 to zero. On chr22, transfers fell
from 126.01 MB to 0.05 MB and calls from 51 to zero. Result columns
and other summaries still move back to the host. The absolute time in
this table excludes filling the cache, so do not apply the savings to
an isolated CLI invocation or add them to the Firth percentages above.

### Including the first fill

Jobs 108534 and 108535 started a new 9 GiB scope in each of ten rounds
per chromosome. They alternated eight ordinary scans with eight cached
scans as whole sequences, reversing the order next round and rotating
the starting phenotype. Executables and the native input index were
already warm. The first scan inside each scope had only misses. The
second checked the status and bounds of every retained block. The
median time inside that validation was 51.14 ms and 17.78 ms for chr10
and chr22, included in the measurements.

The rows below are cumulative prefixes of the same sequences. They
include entry into the scope. One close after the eighth scan took
5.28 ms and 1.81 ms respectively in the median. Including that close,
eight calls saved 1,707.56 and 443.78 ms in paired medians. The CSV
records close separately. These results do not include a fresh BGEN
index or the wait between calls while an index is still on probation.

| Chromosome | Scans | Ordinary ms | With scope ms | Paired saving | 95% sign interval ms | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1 | 459.24 | 666.99 | -43.84% | -254.85 to -69.43 | 0/10 |
| 10 | 2 | 991.36 | 873.68 | 9.35% | -7.93 to 156.16 | 8/10 |
| 10 | 4 | 1,975.00 | 1,313.77 | 32.75% | 537.86 to 759.50 | 10/10 |
| 10 | 8 | 3,884.75 | 2,165.90 | 44.13% | 1,575.30 to 1,795.59 | 10/10 |
| 22 | 1 | 178.05 | 221.09 | -22.26% | -55.93 to -19.28 | 0/10 |
| 22 | 2 | 371.10 | 334.01 | 9.41% | 8.59 to 43.32 | 9/10 |
| 22 | 4 | 723.09 | 553.68 | 23.18% | 150.55 to 197.68 | 10/10 |
| 22 | 8 | 1,434.08 | 992.45 | 31.13% | 433.28 to 462.47 | 10/10 |

Leave caching disabled for a one-off scan. With two analyses the result
was positive on chr22 and uncertain on chr10. Four and eight analyses
benefited in all measured rounds. The result assumes that the input
fits the selected budget.

### Release comparison with matched compilation caches

Job 108542 used the release built from `1dc13d98` and the `65fc13a6`
control. Python worker processes loaded separate native libraries
(`3bbb407fb8f9` and `49a6d5c55a14` SHA-256 prefixes, respectively).
Each worker started from a private copy of the same JAX cache and
completed two warmup rounds per chromosome and mode. The resident
scope was disabled. All 144 alternating pairs produced matching Parquet
hashes. The comparison also checked every field, the manifest, correction
counts, finite masks and significance decisions. The Firth timing
improvement persisted. Intervals for the ordinary quantitative and
binary score controls include zero.

| Chromosome | Mode | Baseline ms | Release ms | Paired saving | 95% sign interval ms | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Binary score | 425.78 | 435.32 | -0.96% | -22.53 to 6.67 | 10/24 |
| 10 | Firth | 656.39 | 607.43 | 8.31% | 38.82 to 67.35 | 23/24 |
| 10 | Quantitative | 388.92 | 392.66 | 0.52% | -19.36 to 20.61 | 13/24 |
| 22 | Binary score | 166.40 | 162.25 | 3.71% | -3.58 to 17.10 | 15/24 |
| 22 | Firth | 219.92 | 199.36 | 8.68% | 12.85 to 22.25 | 22/24 |
| 22 | Quantitative | 160.33 | 156.15 | 3.20% | -1.54 to 14.63 | 16/24 |

### Integration with eight sample masks

Job 108538 combined the accepted dispatch and delivery policies on chr22.
It used fresh output directories and the library with SHA-256 prefix
`7b3700da523d`, before the final resume guard. One baseline process ran
first, followed by one changed process. Each discarded the first scan of
each workload. No measured scan added a JAX compilation entry. Savings
here compare the two medians. The second experiment ran the final
release first. The tables keep both process orders separate because
the builds differ in their handling of partial resume.

| Mode | Hot scans per build | Baseline ms | Integrated ms | Time saved |
| --- | ---: | ---: | ---: | ---: |
| Quantitative | 3 | 1,363.22 | 829.05 | 39.18% |
| Binary score | 3 | 1,070.26 | 779.16 | 27.20% |
| Firth, sequential groups | 10 | 1,572.46 | 1,441.56 | 8.32% |

Job 108540 checked all 128 paired phenotype outputs of 418,943 rows
each, including 80 Firth outputs. Every numeric bit, null position,
ordered variant, correction method and status matched. The schema and
semantic manifest fields also agreed. Job 108566 confirmed the first
baseline Firth scan matched each later scan across all eight masks
(72 comparisons). Peak live JAX allocation increased from 699 to
1,560 MB, excluding allocations outside JAX. The final resume guard
has separate Rust tests. These timing results cover fresh runs only.

Job 108571 repeated the same cases in reverse process order, starting
with the release at `1dc13d98` and then running the same control as
job 108538. The table keeps the baseline column first. The CSV records
execution order in the arm names. Peak live JAX allocation reached
2,153 MB in the release and 699 MB in the control. No measured scan
added a JAX compilation entry.

| Mode | Hot scans per build | Baseline ms | Release ms | Time saved |
| --- | ---: | ---: | ---: | ---: |
| Quantitative | 3 | 1,423.97 | 708.69 | 50.23% |
| Binary score | 3 | 1,074.65 | 732.74 | 31.82% |
| Firth, sequential groups | 10 | 1,490.63 | 1,397.45 | 6.25% |

Job 108572 confirmed all 128 paired phenotype outputs in the second
experiment matched bit for bit, including the 80 Firth comparisons.
Both process orders favored the new delivery policies. The spread in
elapsed time, especially for quantitative analyses, limits the
precision of a prediction for another cohort.

### Release validation

The GPU suite in job 108562 checked the release against REGENIE v4.1
on all 418,943 chr22 rows for each of the three workflows. The largest
absolute CHISQ difference in approximate Firth was 0.0000860 with the
existing limit of 0.003. The same release passed the three scheduled
packed8 tests, the cross-workflow resident test with room for one block
and six interleaved Firth dispatch tests. Repeating the near-constant
16,384-row panel in both orders reproduced the full-width binary and
quantitative hashes.

Jobs 108567 and 108569 exercised the cache on private chr22 copies. A
same-length replacement preserving inode and modification time changed
the reference output. The next scan missed all 26 blocks, matched that
new reference and later reused all 26. Changing the sample selection
also prevented stale hits. The tests covered a one-byte budget, one
retained block, an indexed selection and recovery after a failed scan.
With the resident scope active, native preparation rejected corrupted
Adler checksums in the first variant and at zero-based index 1,000.
Separate CUDA checks injected a bad checksum into one of several logical
rows sharing the same compressed member and verified per-row statuses.

The release passed `just check` (108557), `just rust-test` (108556,
427 passed and two ignored) and `just test` (108564, 650 passed and
34 skipped). The CPU suite reported seven JAX buffer donation warnings.

## Overlapping upload checks with Firth computation

The producer already supplies independent device arrays for successive
blocks. In the earlier chr10 trace (108488), both the slab copy and its
metadata copy had finished before the consumer started waiting in 92 of
93 blocks. The full 71.92 ms of GPU idle time shared by that wait and
the following Python transfer fell **after** the current pair of copies.
The trace cannot identify which host activity caused the delay. It does
rule out budgeting 71.92 ms of savings from faster copies alone.

For ordinary compressed approximate Firth, a Rust worker now checks
readiness as soon as the producer submits the upload. It passes ownership
to compute through the existing queue slot after all three inputs have
successfully completed. The decoder still enforces readiness. This lets
the previous batch run during the check without deepening the queue,
copying the slab again or adding a CUDA stream. Resident cache runs,
shared sources, host inputs, binary score and quantitative runs retain
their previous scheduling.

### Alternatives tested

The [timing CSV](gpu-upload-2026-12-23.csv) covers independent scans
outside the resident cache. Pair rows by job, chromosome, mode and
observation. Each single-phenotype job uses its own `adopted` control
from the preceding implementation at `492a02c3` and follows the
[measurement contract](#measurement-contract). Jobs with three arms
rotate the starting arm every two rounds and reverse order within
the pair of rounds.

| Job | chr10 Firth arm | Change | Pairs | Time saved | Paired interval ms |
| --- | --- | --- | ---: | ---: | ---: |
| 108581 | `alias` | Allow the default JAX alias policy | 12 | 2.01% | -22.22 to 63.11 |
| 108583 | `aligned` | Copy the slab into a fresh NumPy allocation | 16 | -1.41% | -32.30 to 14.76 |
| 108583 | `separate` | Wait for each operand separately | 16 | -0.38% | -27.66 to 4.69 |
| 108586 | `early` | Wait on the producer | 16 | 0.79% | -24.92 to 21.04 |
| 108586 | `queue` | Queue two batches | 16 | 2.26% | -63.70 to 38.03 |
| 108588 | `pinned` | Stage the slab through JAX pinned host memory | 16 | 1.92% | -4.91 to 52.93 |
| 108591 | `ready` | Skip waits based on `is_ready()` | 24 | 3.91% | 14.10 to 39.32 |
| 108591 | `future` | Wait on a dedicated Python thread | 24 | 4.05% | 13.36 to 38.84 |

In separate traces from 108586, waiting on the producer reduced overlap
between host-to-device copies and kernels from 43.14 to 17.22 ms. A deeper
queue shifted the overlap of idle time and readiness checks from the next
transfer to the one two batches ahead. The `ready` shortcut omitted explicit
confirmation of success. Production keeps the full check and lets Rust own
the worker and its shutdown. Job 108598 repeated the Python experiment in
all six cases. Only chr10 Firth had an interval entirely above zero.

The exploratory series retain two exceptional observations, 38.63 s for
`ready` in 108581 and 21.47 s for the control in 108586. Other GPU jobs
were starting on the same node around those times. The cause is unknown.
The later confirmation runs were scheduled separately from our GPU tests.

### Native worker results

Job 108605 compared the Rust worker (`guarded`) with the control using
24 hot pairs per case. The release rebuild (`release`) includes the explicit
module path needed by the Criterion benchmark and a Python docstring fix.
Its separate Firth runs used the same control. Positive values favor the
worker. Binary score and quantitative are controls for run-to-run variation.

| Job | Chromosome | Mode | Control ms | Candidate ms | Paired ms saved | Time saved | Paired interval ms | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 108605 | 10 | Binary score | 449.43 | 440.00 | 13.00 | 2.90% | -10.56 to 17.69 | 14/24 |
| 108605 | 10 | Firth | 608.30 | 575.90 | 31.25 | 5.03% | 20.92 to 48.71 | 21/24 |
| 108605 | 10 | Quantitative | 406.67 | 399.61 | 3.36 | 0.85% | -3.78 to 17.88 | 14/24 |
| 108605 | 22 | Binary score | 162.64 | 168.45 | -2.57 | -1.57% | -15.81 to 1.95 | 8/24 |
| 108605 | 22 | Firth | 201.40 | 195.51 | 6.96 | 3.25% | -2.00 to 12.28 | 15/24 |
| 108605 | 22 | Quantitative | 153.69 | 157.39 | -4.49 | -2.93% | -12.76 to 3.43 | 10/24 |
| 108616 | 10 | Firth | 602.37 | 575.20 | 24.16 | 4.00% | 19.03 to 30.70 | 36/36 |
| 108617 | 22 | Firth | 202.61 | 197.51 | 6.25 | 3.15% | 1.47 to 10.36 | 46/64 |

The shorter chr22 case was inconclusive in the first series. The 64-pair
repeat resolved a smaller absolute saving. Neither control mode showed a
clear improvement. Peak live JAX memory reported by each
process in the confirmation runs was 421,779,712 bytes, excluding memory
outside JAX. The measurements cover a V100 and this cohort.

All 916 unprofiled hot single-phenotype scans in the CSV, including the
exploratory arms, matched their reference Parquet digests and left the
populated compilation cache unchanged. Comparing representative outputs
for each native case gave zero differences in BETA, SE, CHISQ and LOG10P.
All decisions, row order, schemas and correction statuses matched. Firth
corrected 62,875 rows on chr10 and 17,938 on chr22 with zero failures.

### Where the time went

After the 36 pairs in 108616, a separate XPlane capture of each build
recorded 93 slab copies, 93 metadata copies and 93 decoder launches.
Both sent 466.344 MB in 192 host-to-device copies and recorded 981
device-to-host copies.
The capture includes Python markers around upload, wait and compute.
Pairing a check with the preceding compute callback uses FIFO order.

| chr10 Firth trace | Control | Release |
| --- | ---: | ---: |
| Checks overlapping the previous compute callback | 0 of 92 | 92 of 92 |
| Checks finished before their own compute callback | 0 of 93 | 93 of 93 |
| Readiness checks on the host, ms | 103.12 | 245.72 |
| Checks overlapping GPU kernels, ms | 9.63 | 202.70 |
| GPU idle during a check and the following transfer callback, ms | 74.50 | 16.33 |
| GPU idle across all streams, ms | 156.77 | 98.44 |
| GPU kernels active, ms | 416.19 | 416.75 |
| Host-to-device copies active, ms | 53.85 | 52.50 |
| Host-to-device copies overlapping kernels, ms | 38.72 | 44.98 |

Checks start earlier and spend longer waiting, mostly while kernels run.
The activity window spans the first input submission through the last
device event. Intersections overlap and cannot be added. Each column comes
from one instrumented scan. Use the uninstrumented pairs above for elapsed
time savings.

### Upload validation and recovery

Job 108610 ran 128 consecutive hot chr10 Firth scans after two warmups.
Every scan reproduced the reference Parquet digest. An injected exception
on the third readiness check reached the caller with the upload error.
Only the first two uploads reached the decoder. A fresh scan in the same
process reproduced the reference. This injection exercises the software
error path. It does not simulate a CUDA device reset.

Job 108613 checked all 418,943 chr22 rows against REGENIE v4.1 in all
three modes. The maximum absolute CHISQ difference for Firth was 0.000086
against the existing 0.003 limit. Three scheduled packed8 tests, a
partial-residency test and six interleaved Firth tests also passed.
The release passed `just check` (108612), `just rust-test` (108615,
429 passed and two ignored) and `just test` (108614, 651 passed and
34 skipped, with seven JAX buffer donation warnings).

### Eight sample masks

Job 108619 used the same eight-mask chr22 Firth case as the earlier
integration study. Groups still execute sequentially. The release
(`01-trial`) ran first and the preceding implementation (`02-base`)
ran second in a separate process. Each process discarded its first
run and completed ten hot scans without adding JAX cache files.
Median elapsed time was 1,326.98 ms for the release and 1,370.57 ms
for the control. The 3.18% difference compares two medians in a single
process order and is sensitive to drift.

Job 108620 compared all 80 paired phenotype outputs, each with 418,943
rows. The numeric bits, null positions, ordered variants, correction
methods, statuses and semantic manifest fields matched. Job 108621
verified the first hot release result against all nine later results
for each of the eight masks. All 72 comparisons passed.

## Deferred decoding for the resident cache

The control in these experiments is `1b1b71aa`. All runs use one
16 GiB V100, 1KG zlib BGEN, 2,504 samples and 16,384 rows per block.
The data, output directories and private JAX compilation caches are on
tmpfs. Timings include native execution and Parquet output. The warm
input index is already verified. Cache creation, first fill and teardown
are included in each complete sequence.

The original producer waited for each compressed upload and submitted
the decode before the compute queue could accept the batch. The new
producer reserves bytes and passes the upload to the compute worker.
The consumer checks readiness and submits decoding when it needs the
operands. Every batch still uses the full logical width inside the cache.
Only the first pass saves substantial time. Index admission, first-use
status and integer bounds checks, and vector copies for donation remain.

### First fill and repeated scans

For each pair both workers start a fresh 9 GiB scope and rotate the
starting mode among approximate Firth, binary score and quantitative.
Each arm discards two complete warmup sequences. The harness rejects
backend compilation or a changed compilation cache during measurement.
All 93 or 26 blocks must miss on the first pass and hit before packing
on every subsequent pass. Each Parquet hash must match both independent
reference runs from job 108542. The comparison here is **between two
cache implementations**. For ordinary scans outside a scope, see the
[earlier study](#including-the-first-fill).

On chr22 the two warm workers alternate order after each pair. On
chr10 both decoded copies would leave too little working space on
the card. Four separate processes run in control, candidate, candidate,
control order, with six timed sequences per process. The paired savings
are medians of the individual fractional reductions. Intervals are
descriptive 95% sign intervals for paired milliseconds saved. Several
measurements share the same process.

The first trial used the deferred upload prototype. Jobs 108677 and
108669 measured four-call sequences. Only the four-call row includes
teardown. The first-call results mix three different starting modes.

| Chromosome | Calls | Control ms | Deferred ms | Paired saving | Interval ms | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1 | 653.13 | 478.98 | 28.00% | 30.88 to 210.29 | 12/12 |
| 10 | 2 | 859.29 | 686.39 | 21.44% | 29.16 to 205.91 | 11/12 |
| 10 | 4 | 1,290.78 | 1,129.17 | 12.69% | 33.16 to 217.25 | 11/12 |
| 22 | 1 | 206.26 | 172.12 | 15.96% | 15.05 to 38.84 | 17/18 |
| 22 | 2 | 314.78 | 286.34 | 10.30% | 16.98 to 37.03 | 17/18 |
| 22 | 4 | 526.61 | 499.73 | 5.00% | 5.84 to 42.00 | 15/18 |

The median paired time saved on the initial chr10 pass was 26.14 ms
when Firth ran first, 182.90 ms for binary score and 208.76 ms for
quantitative. Each estimate uses only four observations. The corresponding
medians for chr22, with six observations each, were 13.74, 35.25 and
38.11 ms.

Jobs 108687 and 108685 repeated the comparison with the integrated
version and eight calls per sequence. The baseline and candidate both
timed the unchanged first-reuse checks. The eight-call row includes
teardown, while the shorter prefixes include scope entry and the calls
shown. The later calls use resident data in both versions.

| Chromosome | Calls | Baseline ms | Integrated ms | Paired saving | Interval ms | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1 | 642.63 | 471.09 | 25.82% | 43.22 to 198.92 | 12/12 |
| 10 | 2 | 854.68 | 681.56 | 18.96% | 15.01 to 191.83 | 11/12 |
| 10 | 4 | 1,260.41 | 1,123.82 | 10.44% | 8.38 to 184.06 | 10/12 |
| 10 | 8 | 2,105.34 | 1,971.09 | 5.35% | 19.01 to 148.03 | 10/12 |
| 22 | 1 | 214.46 | 174.18 | 19.63% | 12.12 to 50.37 | 12/12 |
| 22 | 2 | 323.60 | 278.35 | 13.14% | 7.34 to 53.47 | 12/12 |
| 22 | 4 | 537.71 | 492.10 | 6.92% | 17.05 to 56.08 | 11/12 |
| 22 | 8 | 961.08 | 921.91 | 3.31% | 1.68 to 68.92 | 10/12 |

With the integrated version the first pass on chr10 saved a paired
median of 25.24 ms for Firth, 177.41 ms for binary score and 188.84 ms
for quantitative. On chr22 the corresponding values were 9.60, 46.98
and 44.07 ms. Each mode started four paired sequences per chromosome.
First-reuse validation took 52.78 ms on chr10 and 16.27 ms on chr22,
compared with 48.80 and 16.97 ms in the control. This time can overlap
other stages and is included in the second pass. The integrated workers
reported peak live JAX allocations of 7.52 and 2.32 GiB respectively.

The [individual warm timings](gpu-cache-2026-12-24.csv) include both
cache trials, the four-process source test and the rejected ordinary
Firth experiments. Within each job, match rows by chromosome, round
and position. `native_ms` includes complete output. For `cache4` and
`cache8` add `open_ms` and `close_ms` once per sequence. The `cache8`
validation measurement is part of native time. The `source` timings
already include opening and closing the scope. Compare the two source
process medians per version to account for the process order.

### Sequential Firth source reuse

The ordinary cache uses a selection-specific key. Different sample masks
therefore leave the same source to be inflated repeatedly. With
[`share_firth_sources`](../public/performance-guide.md#reuse-source-blocks-across-firth-sample-masks),
the producer can keep pairs and status bits for all samples in a verified
range. The group selector recomputes each group's integer statistics,
moments and sparse decisions. Correction runs sequentially in the
existing order. The earlier concurrent correction experiment had changed
decisions near a candidate batch boundary.

Job 108678 first exercised seven indexed groups, leaving one contiguous
group on the ordinary path. That test retained 26 sources and served 156
hits. Job 108679 found exact matches in all 80 trait comparisons.
The integrated version also uses the source for the contiguous group.

Job 108683 used **eight different masks**, 2,379 samples per mask and
418,943 variants per group on chr22. Each process primed the native index,
discarded one full warmup, then wrote ten fresh outputs per trait. Each
candidate run opened and closed its own 3 GiB scope. All candidate runs retained
26 blocks and served 182 selections without packing or decoding again.
The 26 blocks occupy 2,135,031,808 bytes. Peak live JAX allocations in
the two candidate processes were 2.90 GiB and 2.80 GiB including warmup.
Those figures exclude allocator reservations and other CUDA memory.

| Process order | Baseline median ms | Candidate median ms | Reduction |
| --- | ---: | ---: | ---: |
| Baseline then candidate | 1,372.44 | 734.86 | 46.46% |
| Candidate then baseline | 1,355.07 | 739.09 | 45.46% |
| Median of process medians | 1,363.75 | 736.98 | 45.96% |

Job 108684 compared every hot index with the first baseline process
across both candidate processes and the final baseline. All 240 trait
comparisons matched, including numeric bits, nulls, variant order,
correction methods, statuses, schemas and semantic manifest fields.
Job 108693 used the first candidate process to compare each phenotype
with its first hot result across the nine subsequent calls. All 72
repeatability checks passed.

This comparison applies to multiple sample masks on the same source
ranges with enough budget for all blocks. A single Firth group has no
later group to reuse the source. The option is disabled by default.

### Correctness checks for the cache changes

GPU job 108690 passed the REGENIE v4.1 comparisons for quantitative,
binary score and approximate Firth across all 418,943 chr22 variants.
The largest absolute Firth CHISQ difference was 0.0000860 under the
existing 0.003 limit. The same job checked a one-block cache across all
three modes, a changed sample selection, file replacement, corrupted
Adler checksums and recovery after a failed call. On the synthetic
near-constant panel, binary and quantitative outputs matched the
full-width reference in both execution orders.

The integrated code passed `just check` in job 108692. The CPU run
of `just test` in job 108691 passed 661 tests, skipped 34 and emitted
seven JAX buffer donation warnings.

### Alternatives measured on ordinary Firth scans

These experiments left the resident scope disabled. Each arm completed
two warmups before alternating full native calls. Every timed output
matched its reference. Negative savings indicate a slowdown.

| Job | Experiment | Chromosome | Pairs | Baseline ms | Candidate ms | Paired saving | Interval ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 108663 | Submit decode from the upload worker | 10 | 16 | 578.41 | 601.21 | -4.03% | -31.02 to -9.02 |
| 108676 | Delay the next upload until decode submission | 10 | 24 | 573.46 | 599.67 | -4.61% | -33.42 to -20.65 |
| 108676 | Delay the next upload until decode submission | 22 | 24 | 199.23 | 205.33 | -3.68% | -17.61 to 2.74 |
| 108664 | Precompute FP64 null likelihood contributions | 10 | 24 | 589.58 | 584.05 | 0.53% | -11.60 to 11.40 |
| 108664 | Precompute FP64 null likelihood contributions | 22 | 24 | 205.29 | 212.18 | -3.45% | -12.82 to -4.74 |
| 108682 | Skip inactive Firth slots during initialization | 10 | 24 | 582.39 | 586.84 | -0.26% | -14.23 to 11.10 |
| 108682 | Skip inactive Firth slots during initialization | 22 | 24 | 199.85 | 199.89 | 1.17% | -2.19 to 7.17 |

In the separate chr10 profile the accumulated time for the dense
initialization fusion fell from 12.92 to 11.38 ms with precomputed
contributions. The end-to-end data did not establish a gain across
chromosomes. All four alternatives remain outside the production path.

## Reuse of validated statistics

The previous implementation checked the status and two integer bounds
when Rust produced output, then ran a second check in Python on the
first cache hit. The [binding policy](binding-layer-policy.md) describes
how a successful native invocation now confirms all full-width entries
created by each of its backends. Rust sees only the logical rows of
a partial final block, so the cache still checks it locally. Every new
association continues to run the native output checks.

### Method

The first three experiments compare a release build of the change with
`45a44114` on a 16 GiB V100. Both builds use eight physical CPU cores, four
output writers and tmpfs. The input has 2,504 samples and blocks of
16,384 variants. Each side of a pair starts with a fresh 9 GiB cache
and a warmed native index. A sequence fills the cache in one mode, reuses
it in the next and closes the scope. The starting modes rotate through
Firth, binary score and quantitative. Both calls include completed Parquet
output. Every measured first pass must miss all 93 blocks on chr10 or
all 26 on chr22. All blocks must hit before packing on the repeat.
The harness checks each output against the two reference releases in
job 108542. It rejects a new JAX backend compilation or any change to
the populated compilation cache after three warmup sequences per worker.

In jobs 108700 and 108706 two warm workers alternate order on chr22.
Two resident chr10 copies would leave too little headroom on the GPU, so job 108701
uses four successive workers in baseline, candidate, candidate, baseline
order. Each of the four workers measures 24 sequences.

Jobs 108708 and 108713 isolate the effect within a single warm process
per chromosome. Both sides use the candidate build. After each fill,
the harness checks that only the padded entry lacks confirmation. Outside
the timed calls it clears the full blocks' validation flags on the control
side, forcing the local checks. The candidate keeps its flags. The two
sides alternate order after every pair. These jobs and job 108706
disable the per-check timer.

In job 108708 the highest sampled GPU memory use for the worker was
8,866 MiB (200 ms sampling period). Shorter peaks can fall between
samples.

Repeated measurements within one process can be correlated. The table
gives the two marginal medians, median paired savings in milliseconds
and percent, descriptive 95% sign intervals for the paired differences
and the number of pairs in which the candidate finished sooner.
A positive saving favors the candidate.

### First reuse and complete sequences

| Job | Chromosome | Phase | Pairs | Baseline ms | Candidate ms | Saved ms | Saved % | Interval ms | Wins |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 108700 | 22 | reuse | 48 | 107.35 | 104.57 | 1.96 | 1.93% | 0.68 to 4.76 | 32 |
| 108700 | 22 | total | 48 | 285.85 | 285.89 | 4.86 | 1.61% | -2.59 to 10.18 | 28 |
| 108701 | 10 | reuse | 48 | 204.84 | 198.10 | 6.68 | 3.39% | 3.10 to 11.30 | 33 |
| 108701 | 10 | total | 48 | 676.86 | 665.84 | 4.32 | 0.60% | -0.39 to 17.34 | 30 |
| 108706 | 22 | reuse | 96 | 108.96 | 105.84 | 3.41 | 3.30% | 0.79 to 5.46 | 62 |
| 108706 | 22 | total | 96 | 286.16 | 282.19 | 3.30 | 1.10% | 0.21 to 6.63 | 61 |
| 108708 | 10 | reuse | 60 | 205.87 | 202.73 | 2.86 | 1.40% | 0.72 to 4.17 | 39 |
| 108708 | 10 | total | 60 | 674.60 | 669.85 | 1.41 | 0.20% | -5.50 to 5.48 | 34 |
| 108713 | 22 | reuse | 96 | 106.55 | 103.58 | 1.85 | 1.84% | 0.40 to 3.72 | 62 |
| 108713 | 22 | total | 96 | 278.07 | 278.18 | 0.92 | 0.34% | -2.81 to 5.62 | 51 |

Jobs 108700 and 108701 time the local checks in both builds. On chr22
the count fell from 26 to 1 and the median cumulative check time fell
from 15.92 to 1.46 ms. On chr10 the count fell from 93 to 1 and the
corresponding times were 45.87 and 0.94 ms. These checks run concurrently
with other pipeline work. The paired time saved on the repeat was 1.96 ms
and 6.68 ms respectively. In those two experiments the intervals for
the full two-call sequence include zero.

In both single-process controls the first repeat was faster in the
aggregate and in either execution order. The table below groups these
pairs by the mode of the second call. The counts are too small to claim
a gain for every mode separately. Neither control establishes a time
saving for a full fill and repeat sequence. Only job 108706 showed an
interval above zero for that total. The change targets first reuse
across successful invocations in the same resident scope.

| Repeat mode | chr10 saved ms (20 pairs) | chr22 saved ms (32 pairs) |
| --- | ---: | ---: |
| Binary score | 2.63 | 0.40 |
| Quantitative | 3.10 | 1.77 |
| Approximate Firth | 2.77 | 3.45 |

The [paired timings](gpu-validation-2026-12-24.csv) include the mode
order and opening and closing overhead in the two-call totals. Empty
validation fields denote measurements without an internal timer.

### Correctness checks

All 1,392 timed native calls across 348 pairs produced the reference
Parquet hashes for their chromosome and mode. Job 108705 also checked
all 418,943 chr22 rows against REGENIE in each workflow with unchanged
tolerances. For approximate Firth the largest absolute chi-square
difference was 0.000086 against a 0.003 absolute tolerance.

A GPU test injected a nonzero status into a decoded block. The native
call failed and a retry decoded the block again with zero cache hits,
matching the ordinary scan. Additional checks covered a changed file
with the same length, changed sample selection, constrained budgets,
invalid compressed data and interleaved Firth runs. Unit tests cover
a failed backend with both valid and invalid blocks, deleted arrays,
promotion from a byte match and an invalid status confined to padding.

## Parquet writers and resident Arrow columns

The December 24 follow-up compares the production release at
`5cd3c0f3` with automatic writer sizing and reuse of validated Arrow
columns. It measures the full native call through publication of the
Parquet files. The workload uses the 1KG fixtures and GPU settings in
the [measurement contract](#measurement-contract), with a 9 GiB limit
on cached device payloads. Each worker had one V100 with 16 GiB and
eight pinned CPU cores. Separate allocations on the node could overlap.
The input and output paths used private memory-backed storage.
Filesystem latency on production storage can change the tradeoff.

### Decisions and guardrails

A single phenotype produces 12 files on chr10 and four on chr22.
Six workers allow two full waves of file encoding on chr10.
The engine requires at least 12 planned files, eight available CPU
threads, an implicit writer count and complete resident coverage for
one GPU score or quantitative phenotype. The hint checks the index
generation, contiguous sample selection, width and block boundaries.
It never skips the regular cache checks. Firth, smaller workloads,
partial caches and resumed runs keep the base count. Explicit counts
always win. The manifest separates the runtime pool from the plan
used for resume.

The new native owner shares variant columns and the validated
A1FREQ, N and INFO arrays, including the INFO validity bitmap.
An eligible block no longer returns two uint64 sums and a uint32
status per variant from the GPU. That removes 28.75 MiB of logical
payload on chr10 and 7.81 MiB on chr22 per fully resident scan.
These are array sizes, excluding transport overhead. Reuse increases
host memory for retained arrays and metadata. It leaves the GPU
payload budget unchanged.

The cache must have an exact verified range and a successful native
call. A byte match during index promotion binds new columns to the
new reader and the current call's success flag. An unsuccessful
call cannot authorize reuse of its columns. Padded blocks keep
their local validation and ordinary statistics transfer. The
association, active traits and Firth capacity checks remain live.

### Paired measurements

Each condition ran after warmup with an unchanged compilation cache.
The harness rejected backend compilation during timed calls, checked
coverage and hashed each Parquet dataset outside the measured interval.
Each pair uses the same chromosome, mode and cache state. The tables
give median elapsed milliseconds for each arm and median paired savings.
The intervals use ordered paired time differences and a two-sided 95%
sign interval. Positive values indicate less elapsed time. Slow runs
remain in the sample. The intervals describe these runs on one node.
Consecutive observations within a worker can be correlated.

Jobs 108867 and 108877 first tested adaptive writers and then added
Arrow reuse. Each ran 12 pairs per mode and route on chr10. With
resident data, writer sizing saved 13.63% for binary score and 11.24%
for quantitative analysis. Adding Arrow saved a further 8.90% and
12.84% in that comparison. These percentages come from separate
experiments and cannot be added. Several ordinary runs were slower,
including a 5.85% median slowdown for quantitative in the second
comparison. The separate ordinary control below tests that finding.

Jobs 108888 and 108890 compare separate warmed releases with both
changes active, using 18 pairs per mode and route. Workers rotated
the mode order and alternated ordinary and resident calls. On chr10
the two resident processes would exceed one card's capacity. Four
sequential processes therefore ran in baseline, candidate, candidate,
baseline order. On chr22 the two warmed workers alternated by round.

| Chr | Route | Mode | Before ms | After ms | Time saved | Saved ms [95% interval] | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | ordinary | Binary score | 424.05 | 422.78 | +1.38% | +6.05 [-4.29, +16.95] | 11/18 |
| 10 | ordinary | Binary with Firth | 553.78 | 567.41 | -2.22% | -12.24 [-27.99, +7.16] | 6/18 |
| 10 | ordinary | Quantitative | 380.43 | 386.57 | -1.76% | -6.61 [-17.11, +5.21] | 5/18 |
| 10 | resident | Binary score | 211.11 | 166.67 | +18.11% | +37.45 [+27.31, +50.66] | 17/18 |
| 10 | resident | Binary with Firth | 228.91 | 207.71 | +6.85% | +15.54 [+8.61, +24.28] | 16/18 |
| 10 | resident | Quantitative | 202.65 | 162.62 | +20.08% | +41.23 [+23.01, +52.11] | 18/18 |
| 22 | ordinary | Binary score | 162.28 | 161.39 | +1.38% | +2.20 [-5.02, +8.94] | 12/18 |
| 22 | ordinary | Binary with Firth | 194.31 | 196.26 | -0.47% | -0.92 [-10.15, +10.48] | 8/18 |
| 22 | ordinary | Quantitative | 154.53 | 155.08 | +0.11% | +0.19 [-5.89, +9.23] | 9/18 |
| 22 | resident | Binary score | 104.15 | 92.25 | +12.35% | +12.47 [+7.13, +18.43] | 17/18 |
| 22 | resident | Binary with Firth | 108.28 | 102.08 | +6.26% | +7.11 [+3.95, +11.63] | 14/18 |
| 22 | resident | Quantitative | 100.60 | 91.77 | +9.69% | +9.50 [+2.63, +17.13] | 15/18 |

The chr10 resident binary score trial includes a 1,439.61 ms outlier
with the changes enabled. The comparison measures typical elapsed
time and does not establish a reduction in tail latency.

### Independent controls

Job 108882 held Arrow reuse constant and compared four writers with
the automatic pool in one process. Six workers reduced elapsed time
by 10.93% for binary score (18 of 18 pairs) and 11.37% for quantitative
analysis (16 of 18) on chr10.

Jobs 108898 and 108899 held writer counts constant and disabled only
the cached output columns between calls in the same warmed process.
Warmup instrumentation confirmed that 92 full blocks on chr10 and
25 on chr22 skipped the raw arrays. The final padded block on each
chromosome still returned them. The probes were removed before timing.

| Chr | Route | Mode | Before ms | After ms | Time saved | Saved ms [95% interval] | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | resident | Binary score | 183.53 | 168.78 | +8.48% | +15.30 [+12.50, +22.84] | 21/24 |
| 10 | resident | Binary with Firth | 219.24 | 209.28 | +4.26% | +9.30 [+6.45, +15.10] | 20/24 |
| 10 | resident | Quantitative | 181.02 | 164.40 | +7.59% | +13.61 [+9.08, +29.65] | 22/24 |
| 22 | resident | Binary score | 104.10 | 94.31 | +8.24% | +8.52 [+6.31, +14.40] | 23/24 |
| 22 | resident | Binary with Firth | 114.18 | 107.80 | +4.90% | +5.31 [+1.16, +11.67] | 19/24 |
| 22 | resident | Quantitative | 102.81 | 93.05 | +8.40% | +8.67 [+3.40, +14.38] | 19/24 |

On chr10, job 108905 alternated both optimizations in one process.
Its control requested four writers and disabled output column reuse.
Job 108904 used two independently warmed releases with the genotype
cache closed for the entire run. All three ordinary intervals include
zero. In particular, the data allow a small slowdown for ordinary
Firth. Neither change targets that path.

| Chr | Route | Mode | Before ms | After ms | Time saved | Saved ms [95% interval] | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | resident | Binary score | 211.53 | 163.45 | +22.88% | +47.02 [+39.90, +55.55] | 23/24 |
| 10 | resident | Binary with Firth | 227.31 | 206.46 | +8.10% | +19.16 [+12.12, +25.67] | 23/24 |
| 10 | resident | Quantitative | 200.09 | 166.25 | +17.85% | +35.82 [+29.09, +42.32] | 23/24 |
| 10 | ordinary | Binary score | 424.18 | 425.10 | +0.06% | +0.29 [-9.31, +13.07] | 12/24 |
| 10 | ordinary | Binary with Firth | 565.86 | 570.98 | -0.72% | -4.08 [-17.63, +2.21] | 7/24 |
| 10 | ordinary | Quantitative | 380.77 | 377.42 | +1.04% | +3.99 [-4.33, +24.64] | 16/24 |

### Reproducibility and validation

The [paired timings](gpu-output-2026-12-24.csv) include all 684 pairs.
A value of one in `base_first` means the control ran first. The
`writers`, `columns` and `joint` experiments isolate the writer,
column and combined changes. The `release` and `uncached` rows compare
builds. The prototype rows record the earlier screening runs. Percentages
use the median of the per-pair time savings relative to the control.
The median times in the two arms are computed independently.

The 1,368 timed datasets matched one reference hash per chromosome
and mode, with 1,515,830 rows on chr10 and 418,943 on chr22. Job
108887 also checked that resuming an interrupted six-writer scan
without a cache used four workers and preserved the plan hash and
results. Job 108889 checked chr22 against REGENIE 4.1 in all three
modes using the existing tolerances and exercised rejection of invalid
cached statistics. The largest absolute Firth chi-square difference
from the reference was 0.000086, below the 0.003 tolerance.

## Private CUDA workspace pool

The December 24 workspace experiment compares `fef70658` with a
release that changes only the CUDA allocator for packed8 decompression.
Each scan uses the writer and Arrow policies above. Each allocation
and free remains ordered on the calling XLA stream. The driver can
retain free pages in a pool dedicated to this decoder and CUDA context.
The release threshold is 192 MiB. An ordinary scan with 16,384 variants
per full block and 2,504 samples needs 120 MiB for the inflated rows
alone, plus descriptors, status arrays and temporary storage. The
threshold allows for these buffers and driver allocation granularity.
Larger workspaces and concurrent calls may use more memory.

### Locating the stall

In job 108915 a warmed, instrumented ordinary Firth scan on chr10 had
83.46 ms of GPU idle time between blocks. Of that, 32.00 ms occurred
inside the foreign function before it issued the descriptor kernel,
22.97 ms during the producer's readiness check after input copies
and 10.39 ms entering Python on the compute thread. The queue handoff
accounted for 0.54 ms. The trace maps idle time to overlapping host
intervals. It does not establish the reason for each host delay.

In the independent Nsight Systems trace 108809 the 93 calls to
`cuMemAllocAsync` on this path took 41.75 ms in total. All 92 gaps
between a free and the next allocation included a stream synchronization
for Firth. Binary score and quantitative analysis had no such
synchronizations. These measurements motivated retaining free pages
across synchronizations without changing the device's current pool.

### CUDA driver calls

Jobs 108951 and 108950 captured the control and private pool releases
in Nsight Systems on chr10. The [per-block API times](gpu-allocator-2026-12-24.csv)
are host durations for the allocation immediately preceding the CUDA
descriptor launch. The first block has no preceding free in the trace.
The count of synchronizations between consecutive blocks was unchanged.

| Mode | Control total ms | Private pool total ms | Control calls ≥ 50 µs | Private calls ≥ 50 µs |
| --- | ---: | ---: | ---: | ---: |
| Binary score | 10.58 | 0.82 | 17 | 0 |
| Binary with Firth | 35.28 | 0.77 | 93 | 0 |
| Quantitative | 6.05 | 2.50 | 10 | 3 |

The importer reported missing device metadata (`NumTpcs`) and warned
that CUDA and NVTX events could be incomplete. For each mode in both
builds, the analysis matched all 93 expected allocations to all 93
descriptor launches and their kernels. These are single traced scans.
The unprofiled comparisons below measure the effect on the whole call.

### Timed scans

The workload, timing boundaries, 16 GiB GPU, CPU affinity and paired
interval method follow the [output study](#parquet-writers-and-resident-arrow-columns).
Jobs 108934 and 108935 ran two warmed workers with the cache closed
throughout. Each mode used 24 adjacent pairs with a balanced order.

| Chr | Route | Mode | Before ms | After ms | Time saved | Saved ms [95% interval] | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | ordinary | Binary score | 422.72 | 419.01 | +0.96% | +4.03 [-2.34, +12.60] | 16/24 |
| 10 | ordinary | Binary with Firth | 567.72 | 530.85 | +6.10% | +34.59 [+25.84, +40.02] | 22/24 |
| 10 | ordinary | Quantitative | 385.98 | 382.06 | +0.34% | +1.29 [-16.14, +11.42] | 13/24 |
| 22 | ordinary | Binary score | 162.85 | 160.37 | +3.44% | +5.42 [-1.90, +10.64] | 15/24 |
| 22 | ordinary | Binary with Firth | 197.54 | 187.24 | +5.84% | +11.19 [+3.03, +18.17] | 19/24 |
| 22 | ordinary | Quantitative | 160.91 | 155.48 | +2.99% | +4.73 [+1.27, +8.68] | 18/24 |

Firth saved time on both chromosomes. The other two modes showed
smaller and less consistent effects. Job 108934 includes a 16.68 s
Firth run with the private pool, compared with a maximum of 0.63 s
for the control. A quantitative run with the control reached 1.93 s.
None of these observations were removed. The unprofiled calls
provide no breakdown of these stalls. A lower median does not imply
a lower mean or improved worst-case latency.

### Mixed workload control

Jobs 108952 and 108953 alternated ordinary scans with full cache hits
in the same workers. The 12 pairs per mode and route used the same
process schedule as the output study. On chr10 the ordinary Firth
scan saved time in all 12 pairs. The longest such call with the private
pool took 540.05 ms. All intervals for full cache hits include zero.
A resident hit bypasses inflation and allocates no decoder workspace.

| Chr | Route | Mode | Before ms | After ms | Time saved | Saved ms [95% interval] | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | ordinary | Binary score | 431.44 | 409.85 | +3.15% | +13.50 [-1.77, +41.96] | 9/12 |
| 10 | ordinary | Binary with Firth | 560.98 | 521.50 | +7.60% | +42.63 [+25.65, +48.63] | 12/12 |
| 10 | ordinary | Quantitative | 397.32 | 379.78 | +3.00% | +11.69 [-0.04, +35.96] | 9/12 |
| 10 | resident | Binary score | 173.64 | 168.88 | +1.06% | +2.01 [-5.08, +12.30] | 6/12 |
| 10 | resident | Binary with Firth | 211.93 | 209.65 | +1.00% | +2.16 [-2.71, +10.12] | 8/12 |
| 10 | resident | Quantitative | 165.08 | 171.71 | -3.37% | -5.74 [-11.54, +2.87] | 3/12 |
| 22 | ordinary | Binary score | 158.42 | 159.44 | -2.02% | -3.25 [-18.25, +6.78] | 6/12 |
| 22 | ordinary | Binary with Firth | 189.95 | 183.91 | +2.20% | +4.16 [-15.99, +11.78] | 8/12 |
| 22 | ordinary | Quantitative | 150.03 | 152.00 | -2.24% | -3.40 [-9.95, +2.85] | 4/12 |
| 22 | resident | Binary score | 92.90 | 94.51 | -3.37% | -3.00 [-8.65, +4.84] | 5/12 |
| 22 | resident | Binary with Firth | 105.68 | 105.97 | -2.02% | -2.00 [-17.40, +7.22] | 5/12 |
| 22 | resident | Quantitative | 91.96 | 91.87 | -2.84% | -2.41 [-11.31, +2.94] | 4/12 |

### Reversing the process order

Job 108956 repeated the chr10 cache-off comparison with the private
pool worker launched first. The table keeps the original labels,
with the previous allocator as the control.

| Chr | Route | Mode | Before ms | After ms | Time saved | Saved ms [95% interval] | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | ordinary | Binary score | 422.11 | 402.56 | +4.05% | +17.16 [+3.53, +25.75] | 20/24 |
| 10 | ordinary | Binary with Firth | 556.46 | 522.88 | +5.58% | +31.06 [+27.09, +34.46] | 24/24 |
| 10 | ordinary | Quantitative | 371.04 | 373.82 | -0.49% | -1.80 [-6.54, +11.53] | 11/24 |

Firth improved in 24 of 24 pairs. Its maximum was 534.14 ms with the
private pool and 566.30 ms with the previous allocator. The long
stall did not recur in this series. The consistent benefit across
the two chromosomes is on ordinary Firth. The binary score and
quantitative gains vary between series.

### Numerical and resource checks

The [workspace timings](gpu-workspace-2026-12-24.csv) give all 360
pairs. The `uncached` and `reverse` experiments kept the cache closed
and the `mixed` runs alternated ordinary and resident scans. Every
row uses `base_first` to indicate whether the previous allocator ran
first in that pair. All 720 timed Parquet datasets matched the six
reference digests from the output study. The writer count matched
within every pair.

Job 108945 checked the private pool build against REGENIE 4.1 on
418,943 chr22 variants in each mode. The maximum absolute Firth
chi-square difference remained 0.000086. The GPU tests also exercised
invalid mappings, padded slots, cached repeats and the split inflate
boundary. A separate CPU diagnostic in job 108947 compared the pool
property layout against the installed CUDA headers and simulated 13
driver scenarios, including refused pool creation, allocation failure
and cleanup during exception handling. The fallback checks used a
simulated driver. The performance results apply to the V100.

## Native Firth uploads

The control for this study is `a25593bf`, with the decoder workspace
pool enabled. The change applies to ordinary approximate Firth on
Linux with one local CUDA device and the resident cache closed.

### Where the compute worker waited

In job 109055 all 276 transitions in three warmed chr10 traces had
both input copies complete before the next decoder needed the data.
The median GPU idle time overlapping the upload check and entry to
Python was 33.90 ms per scan. Passing the ready batch through the
channel accounted for 0.29 ms. Of 164 delays above 50 microseconds,
132 primarily overlapped JAX calls that materialized results. This
timing alone cannot identify the thread holding the Python lock.

Rust now stages the compressed bytes and waits for their CUDA stream
without entering Python. The worker imports the completed buffer into
JAX using DLPack. Python still submits metadata and confirms all three
operands before decode. A separate [ownership description](binding-layer-policy.md)
covers cancellation, fallback and buffer reuse.

### Choosing the handoff

Giving the compute worker priority by holding back the next producer
submission failed to improve throughput in jobs 109075 and 109076.
Deferring materialization until the next compute call entered Python
saved a median 26.98 ms on chr10 with the old transfer in job 109105.
After native staging, this extra policy saved 8.45 ms in job 109124
but won only 18 of 34 pairs in the reversed comparison 109144. The
scheduler keeps its existing result delivery order.

The first direct import changed the output placement of the JAX
decoder. In job 109087, forcing explicit device placement on the old
JAX transfer reproduced the changed values. The largest absolute
chi-square change was 0.00012136. That implementation was rejected.
Compiling the decoder from uncommitted shapes restored the original
placement. All 32 timed chr10 scans in the new comparison 109107
matched the original Parquet digest.

Sending metadata through a second native transfer gave an inconclusive
result in the separate prototype comparison 109174. It won 18 of 28
pairs with a median saving of 5.98 ms. The implemented path leaves this
smaller transfer with JAX.

### Transfer overlap

The [GPU traces](gpu-firth-overlap-2026-12-24.csv) compare three
warmed scans per build on chr10. Jobs 109058 and 109150 used the
control and pilot builds respectively. In every scan the trace
contained the same counts by kernel name, with 6,578 launches in
total. Each scan copied 442,040,160 bytes of compressed input and
24,253,280 bytes of metadata in 93 transfers of each kind.

For each of the 92 block transitions, measure from the end of
`input_scatter_fusion_6` to the next `build_nvcomp_descriptors`.
The table reports independent medians of the per-scan totals. A
gap is idle when no GPU kernel, copy or memset is active.

| Metric on chr10 | Control | Native upload |
| --- | ---: | ---: |
| Time between blocks without a kernel | 53.34 ms | 15.84 ms |
| Time between blocks with only copies active | 3.76 ms | 0.76 ms |
| Idle time between blocks | 47.09 ms | 14.92 ms |
| Compressed input copy time in the full scan | 47.30 ms | 49.72 ms |
| Fraction of that copy time overlapping a kernel | 79.43% | 97.87% |

The copy duration increased slightly. More of the copy overlapped GPU
work. The paired timings below were collected without the profiler.

### Paired measurements

Each pair compares two warmed processes on the same V100 PCIe 16 GiB
with x64 enabled, eight pinned physical CPU cores, four Parquet writers
and private memory-backed input and output. Timings include the full
native analysis through output completion. Compilation during measurement
was forbidden. The runs alternated the order within pairs and varied
the order of the three phenotypes. The [paired times](gpu-firth-upload-2026-12-24.csv)
include every measured call. The pilot used the same transfer before
a fix to error handling during CUDA context restoration. The second
series uses the final release. A separate chr22 replication starts
the two processes in the opposite order and compares Firth alone over
96 pairs. Each row reports two medians, the median percentage saved
within pairs and the median time saved with a distribution-free 95%
sign interval. Positive values favor the new build.

| Job | Chromosome | Mode | Control ms | Native ms | Saved | Saved ms [95% interval] | Wins |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 109141 | 10 | Firth | 537.00 | 494.50 | +7.05% | +37.31 [+26.46, +49.93] | 22/24 |
| 109141 | 10 | Binary score | 417.05 | 420.18 | −2.03% | −8.30 [−15.02, +11.25] | 9/24 |
| 109141 | 10 | Quantitative | 395.60 | 400.86 | −0.43% | −1.75 [−21.86, +24.56] | 11/24 |
| 109143 | 22 | Firth | 186.67 | 181.32 | +2.00% | +3.75 [−2.77, +11.90] | 16/24 |
| 109143 | 22 | Binary score | 161.71 | 164.99 | −2.51% | −4.15 [−8.95, +2.38] | 8/24 |
| 109143 | 22 | Quantitative | 154.56 | 154.41 | −0.07% | −0.09 [−7.27, +6.18] | 12/24 |
| 109159 | 10 | Firth | 530.86 | 489.42 | +8.42% | +44.47 [+38.20, +52.11] | 23/24 |
| 109159 | 10 | Binary score | 414.97 | 414.94 | +0.69% | +2.85 [−6.13, +11.02] | 14/24 |
| 109159 | 10 | Quantitative | 378.32 | 380.42 | −0.53% | −1.99 [−12.06, +15.38] | 10/24 |
| 109160 | 22 | Firth | 184.05 | 179.49 | +2.76% | +5.00 [−1.00, +12.51] | 15/24 |
| 109160 | 22 | Binary score | 158.78 | 156.42 | +0.14% | +0.23 [−3.70, +5.55] | 13/24 |
| 109160 | 22 | Quantitative | 151.67 | 152.90 | −1.57% | −2.36 [−7.46, +6.72] | 11/24 |
| 109185 | 22 | Firth | 184.42 | 179.62 | +2.13% | +3.97 [+1.88, +6.31] | 67/96 |

The largest improvement is ordinary Firth on chr10. On chr22 the
initial intervals included zero. The separate 96-pair run confirmed
a smaller saving. Both orders improved, with median savings of 2.39 ms
when the control ran first and 4.39 ms when the new build ran first.
The other two modes use the existing transfer path. All their intervals
include zero. All 768 timed Parquet datasets across the five comparisons
matched their corresponding reference SHA-256 digests. The numbers of
rows, chunks and files matched for each chromosome.

The long pauses need separate investigation. In the pilot, one native
chr10 Firth call took 2,569 ms. In the final paired series the slowest
Firth call took 1,185 ms versus 713 ms in the control. For that 1,185 ms call, 498 ms
elapsed between the execution plan and the completed artifacts messages.
The separate control stress test also had one 2,573 ms call. The traces
do not identify a single cause or establish a tail latency improvement.

### Failure and recovery checks

Job 109166 observed native upload and decode of all 93 blocks in each
of two warmed chr10 calls. Rejecting the third DLPack import after
creating an unconsumed capsule stopped decoding after block two.
A second export of the same allocation failed. The next clean run in
the same process matched the original digest. A separate simulated
driver test in job 109152 checked 13 paths, including context restoration
failure during an allocation error.

In a GPU regression test, retaining four imported arrays across the
whole chr22 call forced the remaining batches onto the fallback path.
The complete output matched the ordinary run and the four arrays
remained readable with identical bytes after the backend was released.
All three chr22 workflows passed the existing REGENIE 4.1 checks on
418,943 variants each. The maximum absolute Firth chi-square difference
was 0.000086.

Jobs 109099 and 109167 each ran 128 consecutive warmed Firth scans of
chr10, first with the control build and separately with the final build.
Every output matched the same digest and contained 1,515,830 rows in
93 blocks. Median times were 537.00 and 488.87 ms respectively. One
control run and two native runs exceeded 900 ms. The maximum in the
native stress series was 1,681 ms.

## Concurrent native library verification

On 2026-12-24 we reproduced the multi-second pauses from the upload
study on the landau node. The trigger was a second process computing
a checksum of the same loaded extension. Changing how the tools read
that file removed the long pauses on this BeeGFS installation.
The engine and the statistical calculations are unchanged.

### Evidence from archived runs

Across 31 jobs with 3,598 measured calls,
[22 calls lasted more than 900 ms](gpu-long-calls-2026-12-24.csv).
All were on chr10. Nineteen intersected a window in which a second job
on the same node verified the same build, including 13 at
shutdown, two at startup and four during REGENIE qualification. Two
more overlapped a broader launch window that included `sha256sum`.
One 973 ms call remains unexplained. The windows use report timestamps
and filesystem times with one-second resolution. They identify
candidates but cannot establish the cause of each historical delay.

On this node the BeeGFS client uses buffered I/O with
`tuneCoherentBuffers=1`. Its ordinary read path in
`FhgfsOpsFile.c` calls `invalidate_inode_pages2` on the file's mapping.
A running worker then faults code pages back into memory. It can block
before preparing the plan, during computation or after producing results.
During one 25.01 s Firth scan the worker incurred 14,466 major page faults
and threads waited in `folio_wait_bit_common`. In four deliberate
`sha256sum` trials, both workers using that extension on separate GPUs
stalled together for 20–30 s each time (jobs 109425 and 109426).

A CPU-only reproduction in job 109435 mapped 8 MiB of a library and
revisited every page. Hashing that file with `hashlib.file_digest` in a
second process caused 117 and 116 major faults in the observer. Hashing
a byte-identical copy with a different inode caused zero. The same
experiment on tmpfs produced zero in both cases.

### Controlled GPU measurements

[Individual calls and reader timings](gpu-file-verification-2026-12-24.csv)
cover one exploratory study and two repetitions of the comparison.
Each job used a private BeeGFS copy of the 53,646,240-byte extension
from `13ef17eb` with SHA-256
`4891138fd2b6170148363472bbd35922b67baac2d7e4cb22bfa7547f6ccee8b0`.
The worker ran on a V100 PCIe 16 GiB with x64, eight physical
CPU cores, four Parquet writers and the resident genotype cache closed.
Inputs, JAX cache and outputs lived on tmpfs. After three warmups per
mode, the harness rejected compilation and checked that the cache tree
stayed unchanged.

For the four-way test each cycle shuffled `[none, actual, stream, parity]`
with `random.Random(141 + cycle)`. The two-way test shuffled `[none, actual]`.
For each operation the worker ran approximate Firth (`firth`), quantitative
(`qt`) and binary score-only (`bt`) in that order. A second process on the
host waited 120 ms after releasing the worker before reading. The CSV
reports the actual offset from the worker's start marker, the reader duration
and the scan wall time through output completion separately. The scan
time excludes any wait for the reader after the worker returned.
Use a disposable copy for the entire experiment, including loading the
library into the worker.

| CSV action | Concurrent operation on the loaded library |
| --- | --- |
| `none` | No reader |
| `stream` | Previous benchmark command, `hashlib.file_digest(source, "sha256")` on a newly opened binary stream |
| `parity` | Previous parity command, `tests.parity.harness.sha256_file(path)` using 1 MiB reads |
| `actual` | `tooling.common.native_artifacts.file_digest(path)` |

Exploratory job 109439 ran four cycles of Firth alone. The median was
491.88 ms with no reader, 493.85 ms for opening the file (`open`),
487.29 ms for hashing a separate inode (`separate`) and 558.36 ms with
`ldd`. Mapped hashing (`map`) and a pipe prototype (`splice`) took
483.63 and 487.27 ms respectively. The pipe lets us handle a file
truncated during verification without accessing a truncated mapping.

Jobs 109443 and 109444 tested the initial helper. Jobs 109464 and
109465 repeated both comparisons after adding a regular-file check
before opening the path. In the first four-way comparison all 48 scans
with a legacy reader exceeded 900 ms. The longest took 4,311.67 ms.
Across both initial jobs the longest of 168 scans with the new reader
took 518.01 ms.

The four-way comparison in job 109464 measured eight calls per cell.
All values are median scan times in milliseconds. The old benchmark and
parity columns deliberately reproduce a read during every call.

| Mode | No reader | Old benchmark | Old parity | New reader |
| --- | ---: | ---: | ---: | ---: |
| Approximate Firth | 499.16 | 3,353.83 | 2,829.48 | 497.95 |
| Binary score only | 420.96 | 2,987.92 | 2,573.69 | 435.05 |
| Quantitative | 419.42 | 3,034.81 | 2,562.57 | 415.19 |

Job 109465 paired 48 scans per mode with a reader and 48 without.
The paired difference subtracts the no-reader time from the reader time
within each cycle. All columns are in milliseconds.

| Mode | No reader median | New reader median | Median paired difference | New reader maximum |
| --- | ---: | ---: | ---: | ---: |
| Approximate Firth | 492.73 | 491.50 | -1.32 | 504.20 |
| Binary score only | 418.38 | 418.75 | -0.27 | 461.39 |
| Quantitative | 397.88 | 401.16 | +1.36 | 429.64 |

Across these two final jobs, 48 of 48 scans with the old readers, 0 of
168 with the new reader and 0 of 168 without a reader exceeded 900 ms.
Their maxima were 4,316.62, 506.14 and 754.42 ms, respectively.
Median major page faults per call were 1,598, 0 and 0.
These measurements describe the cost of interference. They provide
no evidence of a faster standalone calculation.

### Verification and scope

Each measured call produced the same per-mode Parquet SHA-256 as the
reference from job 108542, covering 1,515,830 rows in 93 chunks and
12 files. Every reader that computed a checksum matched the extension
digest. In a separate workload, job 109458 ran 285 warm calls while
job 109460 compared all three modes with REGENIE 4.1 on chr22
(418,943 variants each). The two jobs used the same extension on
separate GPUs. All comparisons passed. The longest chr10 call took
683.01 ms. All three qualification report timestamps fell inside
calls with zero major faults.

The benchmark, comparison matrix, Workbench and parity reports hash
native artifacts through a bounded pipe on Linux. The helper checks
file identity and size, rejects concurrent changes and restarts at
byte zero if the filesystem does not support `splice`. Ordinary fallback
reads and external readers can still evict pages. Dependency inspection
with `ldd` also remains a source of smaller delays. See
[benchmarking guidance](benchmarking.md) for collecting checksums
during a run.

## Repeated quantitative scans and alternating inputs

These [per-call measurements](gpu-index-and-moments-2026-12-24.csv)
separate two independent uses of memory. The GPU cache keeps one active
generation. The host index cache can serve multiple files. Each experiment
ran on one 16 GiB Tesla V100 with eight CPU cores, 16,384 variants per
block and automatic writer selection. The full 1KG inputs contained
1,515,830 rows on chr10 and 418,943 on chr22. Timings include output
completion. Warm-up, index admission and Parquet hashing were outside the
timed calls. The harness rejected new JAX compilations during measurement.

### Borrowed moments for quantitative scoring

Jobs 109575 and 109576 each filled a 9 GiB resident cache with a Firth
scan. After warming both quantitative entry points, the harness switched
the production transfer and compute methods in one process and alternated
which ran first. Every call reused all 93 or 26 blocks, including the
padded tail. The control copied the two moment arrays for input donation.
The new path preserves both arrays and uses the same scoring function.

| Input | Copy, ms | Read only, ms | Paired saving, ms | 95% interval, ms | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| chr10 | 158.02 | 144.83 | 14.41 | 11.80–17.47 | 38/40 |
| chr22 | 88.60 | 82.74 | 3.38 | 2.17–8.03 | 29/40 |

Arm times are medians. Savings use the median of individual differences
with a percentile interval from 4,000 bootstrap samples of whole pairs
(seed 108542). In the same cache, six further pairs per binary mode and
chromosome checked that subsequent calls could still use the operands.
This change applies only to verified quantitative hits.

### Alternating BGEN inputs

Two rounds compared the old single slot with eight slots under the same
256 MiB aggregate budget. Both builds contained the quantitative change.
The GPU cache was disabled. Each process bracketed alternating scans with
four same-file calls per mode and chromosome on either side. The second
round reversed the build order within one GPU allocation. Each cell below
summarizes 16 calls from two processes per version. Preparation is the
native preparation stage within the complete elapsed time.

| Input and mode | Alternating preparation, ms | Alternating total, ms | Reduction | Same-file total, ms |
| --- | ---: | ---: | ---: | ---: |
| chr10 quantitative | 255.44 → 9.60 | 632.30 → 374.52 | 40.8% | 378.40 → 383.69 |
| chr10 binary | 259.09 → 9.12 | 665.59 → 410.19 | 38.4% | 411.76 → 416.80 |
| chr10 approximate Firth | 253.44 → 9.06 | 743.27 → 491.41 | 33.9% | 489.96 → 484.31 |
| chr22 quantitative | 76.88 → 9.17 | 210.23 → 142.65 | 32.1% | 142.68 → 142.42 |
| chr22 binary | 76.58 → 8.72 | 219.70 → 155.19 | 29.4% | 150.03 → 154.01 |
| chr22 approximate Firth | 77.03 → 8.78 | 242.57 → 174.60 | 28.0% | 172.23 → 174.02 |

The arrows compare medians from one slot to eight. Jobs 109578 and
109582 ran in that order. Job 109586 ran the eight-slot version (B)
then the control (A). Alternating scans improved in both rounds for
every mode. Same-file medians varied from 1.2% faster to 2.7% slower.
The largest slowdown changed sign between rounds. Same-file chr10
quantitative scans were 2.3% and 1.4% slower in the two rounds. Index
preparation already took about 9 ms on that workload. There is no
demonstrated benefit for repeated access to one file from the host change.

Across all 592 timed calls in these two experiments, every set of Parquet
files matched the reference SHA-256 for its chromosome and mode. The
combined release also passed the three independent upstream REGENIE
comparisons in job 109583. A process that reads each file only once,
exceeds either host cache limit, or has yet to pass the file observation
interval should not expect the alternating-file savings.

## Firth transfers with a partial cache

On Linux with one visible CUDA device, approximate Firth can now use
the existing Rust upload worker for an eligible block that cannot fit
in the GPU cache. The producer checks the verified generation, the
selection, pending entries, possible byte promotions and the remaining
budget. Each retained entry continues through the original path. The
upload worker only handles actual native transfers. If no staging slot
is available the usual JAX transfer accounts for the miss.

The [per-call results](gpu-partial-firth-2026-12-24.csv) cover complete
warm calls including file output. Each pair used two fresh cache scopes
and ran the same phenotype twice per scope. The first call filled the
available space and the repeat used whatever fit. Job 109588 varied
budget order and alternated the two transfer policies within one process
per chromosome. The control declined native staging for capacity misses.
The experiment used the same 16 GiB V100 setup as the other cache tests,
with four writers. Warm-up counted native imports. The measured calls
ran without this instrumentation and rejected further JAX compilation.

### Partial retention on chr10

With 96 MiB, 1 of 93 blocks fit. With 2 GiB, 26 fit. Warm-up observed
92 and 67 native uploads per scan respectively. A 9 GiB budget held
all 93 blocks and the capacity path never ran. Times below are medians.
Paired savings use 14 differences with the same bootstrap procedure
as for quantitative scoring.

| Budget | Pass | Control, ms | Native, ms | Paired saving, ms | 95% interval, ms | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 96 MiB | Fill | 535.90 | 491.72 | 50.39 | 38.21–61.07 | 13/14 |
| 96 MiB | Repeat | 526.27 | 481.55 | 45.15 | 37.57–52.24 | 14/14 |
| 2 GiB | Fill | 533.36 | 509.61 | 24.65 | 8.24–31.02 | 12/14 |
| 2 GiB | Repeat | 438.15 | 410.24 | 25.39 | 16.27–31.38 | 14/14 |
| 9 GiB | Fill | 534.25 | 532.38 | −0.71 | −16.53–17.55 | 7/14 |
| 9 GiB | Repeat | 202.18 | 204.67 | −1.13 | −4.98–1.96 | 5/14 |

A separate release comparison (job 109595, nine calls per cell) ran
the previous build A followed by the prototype B without switching
methods. Repeat medians were 558.13 → 481.03 ms at 96 MiB and
461.47 → 417.11 ms at 2 GiB. With all blocks resident, the median
rose from 201.55 to 205.00 ms. This fixed-order comparison also
includes process variation. Expect a benefit only on misses.

### Smaller input and recovery

On chr22, 96 MiB held one block and 768 MiB held nine of 26. The first
14 pairs at 768 MiB produced a median repeat saving of −4.02 ms, with
opposite signs by execution order. At 9 GiB, where neither policy
transferred a block on repeat, the apparent saving was also negative
(−4.17 ms). Both intervals included zero. A longer series followed
on the final build, which also counts a miss if CUDA submission fails.

Job 109604 used 32 pairs per budget on chr22.

| Budget | Pass | Control, ms | Native, ms | Paired saving, ms | 95% interval, ms | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 96 MiB | Fill | 184.75 | 177.04 | 8.32 | [6.32, 12.26] | 27/32 |
| 96 MiB | Repeat | 183.41 | 171.43 | 4.84 | [2.20, 14.07] | 24/32 |
| 768 MiB | Fill | 184.21 | 186.88 | -1.62 | [-7.02, 2.72] | 12/32 |
| 768 MiB | Repeat | 147.56 | 148.94 | -2.96 | [-4.80, 2.56] | 14/32 |
| 9 GiB | Fill | 187.25 | 184.20 | 3.89 | [-1.36, 6.57] | 20/32 |
| 9 GiB | Repeat | 104.76 | 104.61 | 0.64 | [-0.97, 1.26] | 19/32 |

On the smaller input, only the 96 MiB budget showed a clear benefit.
At 768 MiB, the median repeat was slower in both experiments. The final
paired estimate was a 2.96 ms slowdown, and its interval still included
zero. These results cover one GPU model and two inputs. They do not
establish a portable cut-off by cache size or number of remaining uploads.

All 828 timed Firth calls matched the reference Parquet digest and row
count for their chromosome. Each comparison preserved the hit and miss
counts and bytes retained. The final GPU checks in job 109603 compared
all three modes with upstream REGENIE. The partial-cache recovery test
also interrupted a native import, retried with one resident block and
held all four staging leases to force JAX fallback. The retry counted
each miss once and reproduced every ordered output row.

## Overlapping nvCOMP and association on a V100

The ordinary packed8 path in `6f81d0e6` schedules the DEFLATE kernels and
association on the same compute stream. A resident cache hit skips
decompression, so this experiment kept the decoded GPU cache closed.
Keep the current execution order on this evidence. All three concurrent
implementations increased median wall time in every tested configuration.

### Overlap experiment setup

Each experiment used one 16 GiB Tesla V100 PCIe, eight physical CPU cores,
four output writers and one warm JAX 0.11 process per chromosome. Inputs
and outputs used local memory-backed storage. The full chr10 and chr22
scans covered 1,515,830 and 418,943 variants respectively. The block
width was 16,384. Approximate Firth used a 0.05 threshold, a batch size
of 512 and a candidate capacity of 1,024.

Within each build a switch selected ordinary execution or private
CUDA streams. Each mode ran three warmup pairs before disabling further
JAX compilation. The timed phase rotated modes and reversed the order of
the two arms each round. Times include the full native call through
Parquet completion. Checks of the plan hash, chunk counts, row counts
and complete Parquet digest ran outside the timer. The expected digests
came from both arms of the earlier comparison in job 108542.

### Correctness gate

The early prototype failed warmup in jobs 109616 and 109620. The
producer could overwrite a decoded buffer while an asynchronous consumer
was still reading it. In job 109620, 12 whole binary score blocks had
the exact BETA values of the block two positions ahead. Two more
blocks had partially overwritten inputs. Splitting the output into two views
alone still failed the digest check in jobs 109621 and 109622. All timed
comparisons kept both views alive through result materialization.

The existing Firth path stages compressed bytes. A separate check
delayed that path with extra GPU work every fifth block. In job 109628
all seven Firth scans produced the expected output across 651 native
uploads. This stress check only covers the tested ordering.

### Implementations

The prototype copied descriptors and compressed bytes together, ran
the existing nvCOMP decoder and moment kernels on a private stream
per slot and waited for that stream on the upload worker. Only full
scheduled blocks with contiguous samples were eligible. The tail
used the ordinary decoder.

- **Split** exposed probabilities and statistics as two DLPack views.
  A Python reference held both through the return from `jax.device_get`.
  The four slots used exact output sizes.
- **Pooled** held inputs in Rust, reserved five slots and reused the full
  output allocation for both 13,312 and 16,384 physical rows. Both arms
  of this comparison used the same slot count.
- **Direct** retained the pooled layout and exported an array of shape
  (physical rows, selected samples, 2). JAX processed the small buffer
  of moments separately and used the full-size genotype array directly.
  The full-width score and correction functions were compiled from
  shapes with the original placement. The compact QT path kept its
  fused calculation.

In an initial direct import without this compilation step, jobs
109639 and 109642 produced different Firth Parquet digests during
warmup. The maximum absolute change in chi-square was 0.00011921 on
chr10 and 0.00003862 on chr22. Variant metadata, frequencies, INFO,
sample counts, correction methods and statuses matched. These runs
are excluded from the timing comparison.

### Warm end-to-end comparisons

The [paired timings](gpu-nvcomp-overlap-2026-12-24.csv) retain every
timed observation. The CSV uses `qt` for quantitative traits, `bt` for
binary score and `firth` for approximate Firth. Each cell reports the
median percentage increase in runtime within 12 adjacent pairs. A
positive value means slower execution.
The control in each pair used the same build, process and input.

| Variant | Jobs for chr10 / chr22 | chr10 QT | chr10 score | chr10 Firth | chr22 QT | chr22 score | chr22 Firth |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Split | 109624 / 109627 | 24.6% | 10.2% | 10.2% | 15.6% | 7.2% | 5.8% |
| Pooled | 109632 / 109634 | 14.3% | 6.9% | 10.1% | 12.3% | 9.1% | 11.0% |
| Direct | 109646 / 109648 | 16.8% | 7.0% | 12.4% | 7.3% | 12.0% | 11.1% |

All 432 timed calls matched the reference digests and counts. The
experimental path was faster in six of 216 pairs. For every combination
of implementation, mode and chromosome, the 95% bootstrap interval for
the median paired time difference lay on the slower side of zero. Each
of 4,000 resamples drew six pairs with replacement from each order.
These intervals describe variation within the tested processes.

### Interpreting the trace

Separate JAX traces on chr10 measured the intersection of active
nvCOMP inflation intervals with score and correction kernels across
all GPU streams. Each column uses the mean of two traces. The active
time is the union of all GPU kernel intervals. It excludes periods
with only memory transfers and idle time. The ordinary trace in job
109608 and the JAX stream annotation trial in job 109609 both showed
zero overlap. The pooled implementation in job 109637 processed all
92 full blocks per scan on private streams during the instrumented
warmups, including 61 compact blocks for QT.

| Mode | Inflation, ordinary → pooled (ms) | Association, ordinary → pooled (ms) | Overlap, pooled (ms) | Active, ordinary → pooled (ms) |
| --- | ---: | ---: | ---: | ---: |
| QT | 229.1 → 254.6 | 44.9 → 49.9 | 34.8 | 306.0 → 302.8 |
| Binary score | 229.5 → 253.4 | 79.6 → 90.9 | 37.7 | 344.3 → 349.6 |
| Approximate Firth | 229.7 → 249.3 | 139.8 → 151.0 | 45.0 | 406.3 → 408.7 |

The longer inflation and association kernels consumed much of the
overlap. JAX also issued a `memcpy128` kernel while unpacking each
full-width result from the private stream. These copies occupied about
21 ms in binary score, 20 ms in Firth and 8 ms in QT. The 61 compact QT
blocks avoided the copy by scoring the packed data in the same compiled
call. Transfers and gaps between kernels added time outside the active
intervals.

Job 109649 confirmed that direct import removed the large `memcpy128`
kernel. Mean overlap was 31.0 ms for QT, 42.8 ms for binary score and
47.95 ms for Firth. Active kernel time fell to 299.5, 334.4 and 389.0 ms
respectively. For Firth, the mean time with memory transfers and no
active kernels grew from 4.3 to 34.9 ms. These two profiled runs per
mode help explain why active kernel time can fall while the full call
gets slower. The unprofiled paired measurements determine the decision.

## Two-bit storage for repeated scans

The [optional host cache](../public/performance-guide.md#reuse-exact-genotypes-from-host-memory)
removes DEFLATE from repeated GPU passes when the entire BGEN contains
exact genotypes. The default remains ordinary packed8. The existing GPU
cache has priority when explicitly requested. A full GPU hit can also
avoid transferring the block, while the two-bit path leaves device
memory available between scans.

### Encoding and eligibility

The Rust reader reuses its zlib validation and full sample order.
It accepts only complete, unphased diploid rows with eight-bit
probabilities. Each little-endian word stores sixteen calls starting at
the low end. Codes 0, 1 and 2 reproduce the byte pairs `(255, 0)`,
`(0, 255)` and `(0, 0)` respectively. Any other input pair disqualifies
the whole source. On the GPU, code 3 and nonzero tail padding set a
failure status. Popcounts in the low and high bit planes give the
heterozygous and homozygous alternate counts H and A. The exact dosage
numerator is `255 × (H + 2A)` and the square sum is `65025 × (H + 4A)`.
Both use 64-bit arithmetic before scaling. Scoring, Firth selection,
correction and output use their existing contracts.

Each file starts with an eight-byte version tag and a 32-byte checksum.
A fresh load verifies the opened source identity, the complete BGEN
contents and the complete payload using ordered SHA-256 chunk hashes.
The loader keeps a private snapshot and writers publish with atomic
rename. This protects against stale data and accidental damage. Anyone
who can write to the cache could also compute a new checksum, so use
only trusted private storage. Only a matching verified process-local
index generation and cache directory can skip the file checks on a
later scan. The session still checks the source after delivery.

### What changed on the GPU

Two warm chr10 traces per mode in job 109665 used the same JAX decoder
as the final build. The ordinary references are from job 109608.
Numbers are mean milliseconds across the two traces. The decode column
includes all decoding kernels. Transfer-only time counts GPU memory
operations outside active kernels.

| Mode | Decode, ordinary → two-bit | All kernels, ordinary → two-bit | Transfer only, ordinary → two-bit |
| --- | ---: | ---: | ---: |
| QT | 260.8 → 49.5 | 306.0 → 101.1 | 18.4 → 87.7 |
| Binary score | 263.9 → 49.4 | 344.3 → 132.6 | 8.7 → 58.1 |
| Approximate Firth | 264.9 → 49.4 | 406.3 → 194.0 | 4.3 → 71.3 |

No nvCOMP inflation kernel ran on the new path. The larger transfers
use some of the saved time. With 2,504 samples, each row occupies 628
bytes. The prepared files are 951,941,280 bytes on chr10 and 263,096,244
bytes on chr22, compared with 444,776,009 and 123,480,234 bytes for
the original BGEN files. The original files are still required.

### Warm calls with a prepared host matrix

Jobs 109693 and 109694 used a V100 PCIe with 16 GiB on landau, eight
physical CPU cores, four writers and memory-backed local storage.
The two arms ran in the same process using one release, without the
resident GPU cache. Each timed call included association and completed
Parquet output. Setup, warmup and checking the results were outside
timing. After warming both paths, compilation was forbidden and each
call had to leave the populated JAX cache unchanged.

The [paired observations](gpu-hardcall-storage-2026-12-25.csv) include
all twelve pairs per job and mode, six in each order, with rotating mode order.
Times are separate medians in milliseconds. Savings are medians of
within-pair percentages. The interval is for median milliseconds saved
in 4,000 bootstrap samples stratified by order within each process.

| Input | Mode | Ordinary | Two-bit | Time saved | 95% interval (ms) | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| chr10 | QT | 386.0 | 252.4 | 35.8% | 116.2–149.3 | 12/12 |
| chr10 | Binary score | 418.3 | 256.3 | 38.5% | 153.1–163.3 | 11/12 |
| chr10 | Approximate Firth | 493.1 | 404.5 | 17.7% | 81.4–96.8 | 11/12 |
| chr22 | QT | 160.6 | 118.4 | 26.1% | 35.0–45.7 | 12/12 |
| chr22 | Binary score | 160.3 | 120.3 | 24.0% | 34.5–44.8 | 12/12 |
| chr22 | Approximate Firth | 185.6 | 150.5 | 18.8% | 28.5–37.2 | 12/12 |

### Cost of creating and reopening the file

Each job also measured one build and one first load per mode, each
followed by a scan using the same matrix. The table uses the median
additional time across the three modes. Build includes conversion,
verification and publication. Load includes reading and verifying the
source and payload. Reopening the same file under another directory
forced a fresh load. The file identity and digest had to stay unchanged.

The last two columns estimate the first profitable total number of
scans in a single process, in QT / binary score / Firth order. Each
estimate divides the one-time cost by the median paired saving for that
mode and takes the next higher integer. The estimate assumes a warm
verified index, stable throughput and no intervening matrix eviction.

| Input | Build (ms) | Load (ms) | Starting from BGEN | Starting from a prepared file |
| --- | ---: | ---: | ---: | ---: |
| chr10 | 4342 | 1375 | 32 / 28 / 50 | 10 / 9 / 16 |
| chr22 | 1181 | 423 | 29 / 31 / 34 | 11 / 11 / 13 |

A separate process warmed its GPU using a copy of the prepared file
before opening the original. The original file kept the same inode,
modification time and SHA-256. On chr10 a Firth scan took 520, 1,830 and 359 ms
for ordinary delivery, first load and immediate reuse respectively.
The corresponding times on chr22 were 180, 551 and 136 ms. These are single
observations with warm executables and a verified index. Separate
one-shot CLI invocations cannot retain the in-memory copy. Slower
storage can make both preparation and loading more expensive.

### Replication and verification

The final native extension in both jobs had SHA-256
`ed7e0725880bea60269a11a4e6f78ee4578117c4c9b77671faaf0bbc4a1cefff`.
Other work shared the host during part of the final chr10 job. The
binary score and Firth scans took 525 and 788 ms in the two pairs
where ordinary delivery was faster. The analysis keeps both pairs.
The timings alone cannot establish the cause of the delays.

The CSV also includes jobs 109680 and 109681 before adding explicit
checked size conversions in the checksum and tests. All 72 pairs in
those two jobs favored two-bit delivery. Median time savings for QT,
binary score and Firth were 38.3%, 38.8% and 22.8% on chr10 and 28.7%,
26.8% and 15.2% on chr22. The table above uses only the final build.

Every timed call had to reproduce the reference Parquet SHA-256
from job 108542, the row and file counts, and the same execution plan
as its paired call. Instrumented passes before and after timing checked
all 93 blocks on chr10 and 26 blocks on chr22, including the partial
tails. A separate fault test in job 109686 changed the format tag,
checksum and payload in turn on chr22. Each scan reconstructed the
original cache bytes and produced the reference output.

The CUDA parity test compares all 418,943 ordered chr22 rows and their
schema against ordinary results in all three modes. It checks that the
native bridge supplies a read-only view for each batch and that all three
modes use the same prepared file. The ordinary workflows also run the
project's independent REGENIE 4.1 comparisons with existing tolerances.

## Alternating two-bit matrices

The optional [host cache](../public/performance-guide.md#reuse-exact-genotypes-from-host-memory)
now retains up to eight results within a total budget of 2 GiB of
genotype words. On a single-entry cache, switching between chr10 and
chr22 caused a file read and a full checksum verification every time.
The two matrices together occupy 1,215,037,444 bytes and fit in the
existing budget.

Each entry requires the same verified reader generation and the same
cache directory. A hit moves the entry to the most recent position.
Rejections count toward the entry limit. An active batch owns a
reference to its immutable matrix even after eviction. The reader
still checks the source when finishing the session.

### Host timing method

The [paired host measurements](gpu-hardcall-host-2026-12-27.csv) compare
release builds with baseline `ff38fd6f`. The runs used eight physical
cores on Intel Xeon Silver 4210 hosts, eight Rayon threads and local
memory-backed storage. Both processes ran on the same cores in turn,
with the order balanced separately for each chromosome. The input was
the full 2,504-sample BGEN in each case. The index was already verified.
Timings exclude compilation, the GPU, association and output. These
are measurements of work on the host that feeds the GPU. They cannot
predict the change in the full GPU call time.

Job 109968 on godel isolated the retention change with the original
scalar conversion. Both versions started with prepared files. Each of
12 rounds per build switched to chr10 and then chr22. Eight additional
calls followed each switch on the same source. The reader timing runs
from opening the BGEN through compatibility lookup, read session,
matrix preparation, session completion and release of the reader.
The narrower matrix timing covers only the preparation call within it.

| Source | Reader on switch (ms) | Matrix on switch (ms) | Reader on repeat (ms) |
| --- | ---: | ---: | ---: |
| chr10 | 1,488.896 → 0.985 | 1,470.640 → 0.00147 | 0.938 → 0.910 |
| chr22 | 459.701 → 0.330 | 455.110 → 0.00102 | 0.294 → 0.284 |

These are separate medians. The new cache won all 24 paired switches.
The small changes on repeats are insufficient to infer an end-to-end
benefit for a single input. The harness compared every matrix after
each switch to an independent copy, verified full payload SHA-256
across builds and checked that same-source repetitions used the same
allocation. Both source generations and the persisted files stayed
unchanged.

### Encoding exact calls with AVX2

The new encoder compares 16 complete two-byte probability pairs in
parallel. The low bit of each call records heterozygosity and the high
bit records a homozygous alternate call. Any other pair besides the
three canonical genotypes rejects the row. The tail and CPUs without
AVX2 use the scalar encoder. Tests exercise all 65,536 input pairs in
each of the 16 lanes, unaligned offsets, partial words and invalid
buffer lengths.

Job 109990 on hilbert compared the baseline and the combined build.
Each of eight pairs per chromosome used fresh paths on both builds
to force misses in the host cache. Both binaries temporarily exposed the
same private directory-taking method to avoid changing environment
variables in a multithreaded process. The clock covered the matrix
preparation call. Conversion used a path that prevented publication.
Build included hashing and writing the new file. Load used a renamed
directory containing that file, forcing full verification. The harness
checked matrix equality outside timing and verified that loads left the
file size, inode and modification time unchanged.

| Source | Phase | Baseline (ms) | Combined (ms) | Paired time saved |
| --- | --- | ---: | ---: | ---: |
| chr10 | Conversion | 3,536.66 | 2,261.22 | 35.46% |
| chr10 | Build | 4,898.86 | 3,598.95 | 26.65% |
| chr10 | Load | 1,495.79 | 1,468.44 | 2.08% |
| chr22 | Conversion | 1,000.67 | 656.69 | 35.43% |
| chr22 | Build | 1,361.54 | 1,010.64 | 25.30% |
| chr22 | Load | 419.97 | 394.97 | 5.55% |

Each time column shows the median of eight runs. The last column
shows the median percentage saved within pairs. Conversion and build
were faster in all eight pairs for each chromosome. Loading an existing
file bypasses the encoder, so the smaller changes on load cannot be
attributed to AVX2. All 96 measurements returned the same words as
the reference for that chromosome.

## Reusing two-bit words on the GPU

Job 110107 compared repeated uploads of a warm host matrix with reuse of
its device words on a V100 PCIe with 16 GiB, eight physical CPU cores
and four writers. Each input used 2,504 samples. The full chr10 scan
covered 1,515,830 rows in 93 blocks. The full chr22 scan covered 418,943
rows in 26 blocks. Each final block retained only its logical rows.
The retained payloads were 951,941,240 and 263,096,204 bytes respectively.

The [individual pairs](gpu-resident-hardcalls-2026-12-28.csv) include
all observations. In the `resident` experiment both arms kept the device
allocation live. The control uploaded the words again. The prototype
pinned a single immutable host allocation for the life of each process.
The integrated implementation uses a verified index generation and range
instead of a pointer. It also checks the device, sample count, logical
and padded widths, and successful completion of the filling call. Only
the words are shared. Decoding, statistics, scoring and output still run
for each phenotype. The following timings measure the prototype.

| Input | Mode | Upload (ms) | Reuse (ms) | Paired time saved | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| chr10 | QT | 274.82 | 202.19 | 27.46% | 12/12 |
| chr10 | Binary | 266.38 | 212.57 | 21.43% | 12/12 |
| chr10 | Binary with Firth | 404.76 | 267.49 | 34.61% | 12/12 |
| chr22 | QT | 121.15 | 96.81 | 20.82% | 12/12 |
| chr22 | Binary | 124.57 | 104.74 | 13.93% | 12/12 |
| chr22 | Binary with Firth | 155.82 | 125.60 | 20.20% | 12/12 |

Each time is the median of 12 full calls after warmup, with six pairs
in each order and compilation forbidden. The percentage is the median
of the savings within each pair. Timing includes output and excludes
the first fill. Control latency varied, particularly for chr10 QT,
where median savings by order were 67.52 and 145.73 ms. No outliers
were removed. Every timed result matched the reference Parquet digest,
row count and block count from job 108542.

The independent `switch` experiment in the same file checked the existing
multi-index host cache against the previous single-matrix build. It won
all 36 pairs when alternating chromosomes, saving 73.65–83.16% per call
across the six cases. These savings apply to a different access pattern
and cannot be added to the GPU savings.

### Direct two-bit scoring

Job 110029 stopped during warmup because the direct scoring prototype
changed the Parquet digests in the Firth workflow. Summary job 110673
flagged this failure. A separate comparison in job 111257 checked all
1,934,773 rows. The schema, variant order, missingness, correction
choices and significance decisions at 0.05 and 5 × 10⁻⁸ matched.
All 80,813 Firth-corrected rows were identical. The remaining score
differences were within the project's absolute tolerances. The run
provided no timed comparison, so it does not establish a speedup.
