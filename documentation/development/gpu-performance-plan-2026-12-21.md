# Warm GPU performance plan for REGENIE Step 2

See the [first implementation and measured results](performance-review-2026-12-21.md)
for the follow-up experiments.

**Decision for review, 21 December 2026.** Start with how the engine schedules
Parquet writes and initializes output on shared storage. In parallel, test
whether keeping more of the approximate-Firth iteration on the GPU removes
host synchronization. Keep the current Rust, Python and CUDA boundaries until
a narrower experiment shows a benefit. This baseline predates the engine changes.

| Priority question | Result on one full 1KG chr22 phenotype |
| --- | --- |
| How long does a warm scan take? | 419 ms for BT score, 537 ms with approximate Firth and 410 ms for QT, including committed output. |
| What affects all three modes? | The device spends roughly 134 ms inflating input. Native preparation and finishing output each occupy roughly 90–100 ms in separate diagnostic measurements. |
| What can we test first? | Both traced writer runs finished the third large file last. Changing the output and config location alone shifted complete medians by 86–89 ms. |
| What distinguishes Firth? | The correction program returns 2,326 one-byte control values to the host. Many precede device gaps. |
| Should we port Python now? | Most observed host array-conversion time overlaps GPU activity. The largest extra synchronization is inside compiled control flow. |

The results below concern a warm process on Landau. CPU throughput and startup
are outside this survey. The primary measurements use single traits. The
multi-phenotype section describes a separate experiment. All proposed changes
must pass the same [numerical and behavioral checks](#conditions-for-accepting-a-change).

## Proposed order of experiments

These are proposals for review. Run each in isolation, with the same full-scan
and scientific checks below. Start with the work shared by all modes. The
Firth work can proceed independently once a baseline has been frozen.

| Order | Target | Evidence | First experiment and stop condition |
| --- | --- | --- | --- |
| 1 | Parquet completion, all modes | 83–87 ms waiting at the end with eight physical cores | Start encoding the last full part before all eight chunks arrive. Stop if time moves from finish into stalls or changes the output contract. |
| 2 | Repeated run preparation, all modes | 91–94 ms in a warm process, sensitivity to storage | Split input validation from output setup, then consolidate redundant initial manifest publication. Keep durability and resume checks. |
| 3 | Firth loop synchronization | 2,326 scalar transfers inside correction, 40.26 ms of adjacent gaps | Probe a bounded number of inner updates per device dispatch. Stop on any changed decision or if extra arithmetic offsets the gain. |
| 4 | Firth preparation and padding | About one third of candidate slots unused on both chromosomes | Compare smaller solver batches at constant capacity before changing how candidate operands are gathered. |
| 5 | Packed score memory at large sample counts | One 156.5 MiB FP32 temporary at 2,504 samples in each mode | Prototype tiled reduction only where the full matrix limits usable geometry or memory traffic dominates. |
| 6 | Transfer scheduling and result ownership | Little exposed transfer work in BT score and QT, more in Firth | Measure queue stalls and allocator activity before changing the boundary. |
| Conditional | Multi-phenotype decompression reuse | About 134 ms to inflate a single chr22 scan. Earlier QT results support sharing across masks. | Test reuse only with repeated source chunks and distinct masks. Measure memory and full output per group. |

### 1. Start final output work earlier

`crates/output/src/session/writer_session.rs` accumulates eight chunks per file.
On chr22 the file sizes in chunks are 8, 8, 8 and 2. The 24th chunk releases
the third task. The last 25,727 rows wait until finish to enter the writer.
Only four file jobs reach the eight writers. First measure
per-file ready, start, encode, close and rename times against the last GPU
result. Distinguish the penultimate large part from the short last part.

Try handing each batch to one bounded, ordered file encoder as it becomes
ready, initially for the last two parts. Keep the same files, chunk commitments,
row groups, schema, compression, checksums and atomic replacement rules.
No detached background writes after return. Include writer errors, slow disks,
interruption and a resumed partial generation. On an allocated CPU node use
`cargo bench -p g-output --bench writer` for the paced and ready-all controls,
then measure all three full GPU scans. Reconsider the change if peak RSS or
backpressure grows.

### 2. Stop repeating work at the run boundary

Instrument the existing `native_run_preparation` interval in
`crates/engine/src/run_coordinator.rs` (196–238) and `run.rs` (139–176).
Attribute time to BGEN open and cache admission, sample/LOCO alignment,
fingerprints, leases, directory creation, manifest writes and writer setup.
In `crates/output/src/manager.rs` (245–271) initialization precedes
`extend_manifest_from_plan`. Test building the complete initial manifest
before one atomic publication on fresh runs. Keep the existing recovery path
until failure injection verifies every intermediate state. Retain file sync,
leases, source identity checks and immutable snapshots.

If the input portion dominates at larger sample counts, test reusing the
validated LOCO header lookup within one source and deriving each distinct
mask separately. Protect ambiguous IDs, missing samples, changed files, row
order and stale-source detection. The existing one-entry BGEN index cache
already has a two-second probation and 256 MiB limit. Do not skip validation
or implement a second metadata cache based only on the preparation timer.

### 3. Keep more Firth control on the device

Investigate `src/g/compute/regenie2_binary/firth/scalar_approx.py` (104–176,
272, 357, 447) and `firth/batch/compute.py`. HLO shows nested loops over dense
and compact batches. In this trace the most frequent loop alone generated 772
scalar copies on the compact path. The dense inner reduction
`input_reduce_fusion_25` took 17.09 ms over 338 calls. The existing CUDA
`compute_firth_components` took 10.71 ms over 486 calls.

First try two guarded updates inside the same JAX loop body. Check the
iteration limit before each logical update and freeze all converged or failed
lanes exactly, including fallback eligibility and previous step state. Report
iterations, scalar D2H calls, adjacent gaps, kernels, memory and full BT time.
If the runtime still needs frequent host decisions, test a narrowly scoped
CUDA inner loop with per-lane early exit and the existing JAX fallback.
Preserve the FP32 products widened before FP64 reductions. Reject any change
in convergence, candidate order, line search, correction or failure decisions.
The [September experiment](performance-review-2026-09-24.md) already tested
broad command-buffer changes. A new experiment needs to eliminate specific
control transfers in the existing graph.

### 4. Bound candidate preparation independently of capacity

Run batch sizes 128, 256 and 512 at capacity 1,024 and p = 0.05, interleaved
after warming each shape. Record actual dense/compact lane counts, inactive
slots per iteration, fallbacks and memory. Reducing the hard limit to 512
would already exclude valid workloads here. More batches can increase the
number of host decisions, so test in combination with item 3 only after
isolating each change.

If preparation is still costly, gather and project one active candidate tile
at a time in `firth/batch/prepare.py` (151–197). Preserve full-sample
projection before compacting sparse lanes, exact packed8 flip semantics,
independent trait projections and explicit overflow reporting. Inspect HLO
before claiming an expanded projection allocation. The single-trait trace
does not show a separate full projection matrix for every candidate.
`just bench-firth-compute-gpu` exercises a prepared dense workload with CUDA
components disabled. Use it only as a component control.

### 5. Reduce peak memory of packed scoring

The [packed8 follow-up](packed8-score-experiments-2026-12-21.md) measured
small-trait projections, exact integer summaries and guarded replays. It
includes numerical counterexamples for future kernel changes.

In `src/g/compute/regenie2_binary/score.py` (44–60) and
`src/g/compute/regenie2_linear/score.py` (61–84), benchmark fixed sample tiles
and small-trait packed reductions against the existing matrix product. Plan
chunk width jointly with decoder workspace, candidate capacity, live queued
data and mask count. Compare 2,504, 25,000 and 100,000 samples, starting with
smaller chunks and a verified allocation bound. Only consider a CUDA kernel
if it improves the complete workload for the relevant size range.

Keep the current QT shifted sum of squares. The
[previous collision test](performance-review-2026-09-23.md) gives two
inputs with equal integer moments and unequal shifted FP32 results.
For BT the constant-dosage predicate can be tested from the raw integer
moments and a reference numerator, but the present fused reduction leaves
little isolated upside. A separate kernel for that predicate is low priority.

### 6. Test whether queue waits or copies delay progress

In `crates/engine/src/association_scheduler.rs` (380–392) and
`delivery_execution.rs` (431–439), a full transfer queue sends the producer
to wait for completed output. Measure the time from a free input slot to the
next transfer with no ready result. Only if that interval leaves the device
idle, wake the producer on either free capacity or output readiness, preserving
the current depth and error propagation. Check ordering, bounded memory, abort,
worker failure and shutdown under blocked consumers.

The bridge in `src/binding/engine/array_conversion.rs` (145–175, 235–256)
owns copies of the three raw arrays (20 bytes per variant) and statistics
(16 QT or 17 BT bytes per trait and variant). Measure attach wait, copy time,
allocator calls and the lifetime of the last consumer. Start with bounded
raw-statistics scratch reuse if allocation actually stalls the pipeline.
Retain the pooled input slabs. Only test a second slab width if H2D is exposed.
At 6.05% of roughly 15 ms the ideal proportional reduction in chr22 copy
time is under 1 ms before overlap and additional compilation.

### Conditional shared design for several phenotypes

For equal masks, preserve existing multi-trait batching. With distinct masks,
check eligibility in `crates/engine/src/tiled_delivery_plan.rs`. The existing
two-group compressed QT path limits source arrays to 128 MiB and retained
group state to 64 MiB. At width 16,384, the first limit alone allows at most
4,094 source samples. It cannot cover a large cohort at that width.

First stage one further **compressed host slab** during the drain in
`crates/engine/src/tiled_delivery.rs` (254–308). Test BT score source sharing
separately before considering Firth, which needs different state and workspace
budgets. Use 1, 8 and 32 distinct masks, unequal sizes and disjoint resumed
ranges. Check per-group output identity, number of inflates, device gaps and
peak memory. The [September](performance-review-2026-09-25.md) and
[October](performance-review-2026-10-06.md) comparisons cover earlier QT
implementations. No new multi-mask throughput claim is made here.

## What was measured

The executable baseline is `9fe5dd1f672cd2a26353a7ba1180cc410fed3b33`. The July
scratchpad document is the only addition in snapshot `2fc90cb9`.
A private release wheel built on Landau in Slurm job 106611 supplied the Python
sources and the native library. Its native SHA-256 is
`94b146725380d1581ab01b6b22c3ae0621dfa04a39948029d4fe121e5594a138`.
The measurements use Python 3.14, JAX/jaxlib 0.11.0, one Tesla V100 PCIe 16 GB,
driver 535.274.02 and a separate compilation cache.

The data are full 1KG BGEN chromosomes with 2,504 samples, 8-bit zlib
probabilities, age and sex, one phenotype and its corresponding LOCO predictions.
Each trial starts at the native CLI call and ends after the complete output
lifecycle on BeeGFS. The timer is `tooling/benchmark/native_lifecycle.py`'s
`run_same_process`. Configuration generation, cache snapshots, output checks
and hashing run outside the timer. A new output directory is used every time.
A scan includes reopening inputs and publishing results even with a warm device.

The three modes rotate through all six permutations within one process per
chromosome. Two complete runs per mode are excluded before timing. The chunk
width is 16,384. The host uses eight Rayon workers and eight writers, as in the
performance recipes. The CLI default is four writers. Binary correction uses
approximate Firth at p = 0.05, batch 512 and hard capacity 1,024. Score-only
runs explicitly set `fallback_method = "score_only"`. All timings in the next
table have telemetry off. Each cache remained populated with identical file
contents. All retained scans of a mode on a given chromosome had the same
Parquet digest and complete, contiguous committed ranges.

| Full scan | Hot trials | Median ms | Middle 50% ms | All trials ms | Million variants/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| chr22 BT score | 12 | 419.0 | 415–431 | 404–507 | 1.000 |
| chr22 BT + Firth | 12 | 537.1 | 522–554 | 519–720 | 0.780 |
| chr22 QT | 12 | 409.9 | 404–425 | 398–456 | 1.022 |
| chr10 BT score | 6 | 1,018.7 | 909–1,277 | 883–1,420 | 1.488 |
| chr10 BT + Firth | 6 | 1,576.5 | 1,380–1,875 | 1,321–1,962 | 0.962 |
| chr10 QT | 6 | 1,083.1 | 907–1,260 | 870–1,446 | 1.399 |

Job 106616 used eight logical CPUs (0–3 and 36–39, sibling pairs).
The shared filesystem was also serving validation on a separate CPU node.
All three chr10 modes slowed in the second half of the job. For example, the
BT score median rose from 891 to 1,345 ms across the two sets of three.
All observations are retained. Use chr10 to test scaling and repeat it under
controlled conditions before ranking small differences. Chr10 adds variants
at fixed sample count. Neither fixture measures biobank-scale sample counts.

### Work performed

| Quantity | chr22 | chr10 |
| --- | ---: | ---: |
| Rows per scan | 418,943 | 1,515,830 |
| Chunks / Parquet files | 26 / 4 | 93 / 12 |
| Firth candidates / failed corrections | 17,938 / 0 | 62,875 / 0 |
| Minimum to maximum candidates per chunk | 500–959 | 410–958 |
| Unused slots in candidate preparation | 8,686 of 26,624 | 32,357 of 95,232 |
| Output bytes per scan across modes | 10.72–10.77 MB | 38.89–39.12 MB |

The correction counts come from ordered Parquet rows checked against the
committed ranges. The fraction of unused slots describes the fixed preparation
shape. Dense and compact solver batches are separate, and the solver skips
empty batches. These counts cannot tell us the number of active CUDA threads.
The difference between the chr22 BT medians is 118 ms. It includes differences
in chromosome preparation, selection, execution, synchronization and output.
It cannot be attributed to a single Firth kernel.

### Transfer geometry

A separate read-only walk of every BGEN member (Godel job 106613) subtracts
the four-byte uncompressed length and six-byte zlib envelope, then rounds
each DEFLATE payload up to four bytes. The Rust packer already pools
initialized storage. Each batch exposes the maximum aligned slab length and
three uint32 metadata words per logical variant.

| Byte count | chr22 | chr10 |
| --- | ---: | ---: |
| DEFLATE payload | 103,080,753 | 370,936,589 |
| Aligned members | 103,709,868 | 373,214,664 |
| Fixed slabs | 119,261,064 | 442,040,160 |
| Unused suffix | 15,551,196 | 68,825,496 |
| Metadata | 5,027,316 | 18,189,960 |
| Best possible two-width saving including metadata | 6.05% | 8.07% |

For sorted aligned chunk sizes, test each smaller width equal to the size
of chunk k. The most this saves is the largest value of
`k × (maximum − size[k])` for one-based k. The optimal smaller widths
for the two files differ. Those are optimistic byte reductions. The benefit
in time also depends on overlap, extra shapes and buffer retention.

## Where the time goes

The next two tables come from separate diagnostics. None of these runs is in
the main timing table. Job 106617 used one hardware thread on each of eight
physical cores. This configuration is also useful for future A/B tests.

### Native diagnostics on chr22

Medians in milliseconds over six additional hot scans per mode, telemetry
`profile`. Native preparation covers opening the run, input alignment,
validation and output initialization. Native execution includes finishing
output. The wait estimate is the **per-run** finish time minus terminal
manifest time, then aggregated. It includes flushing the partial file and
waiting for workers. Different medians need not add up.

| Mode | Preparation | Execution | Output finish | Estimated wait | Terminal manifest | All workers summed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BT score | 90.9 | 321.3 | 97.7 | 87.2 | 10.6 | 349.9 |
| BT + Firth | 93.4 | 427.0 | 94.8 | 83.0 | 10.4 | 344.4 |
| QT | 94.2 | 315.1 | 97.0 | 85.3 | 12.0 | 348.1 |

The first allocation independently measured 83.0, 85.5 and 88.1 ms of wait.
Enqueue took under 0.1 ms in the second allocation. The workers run concurrently
with the scan and one another. The final wait matters much more than the sum
of worker times when deciding how to schedule output. Reconfiguring the JAX
runtime took about 0.002 ms on the warm path.

### Device timeline on chr22

One JAX trace per mode after two complete warmups. Times are milliseconds.
Busy time is the union of all GPU events, including transfers. Gaps are the
complement between the first and last GPU events. Other columns are sums
by category that may overlap. No traced duration is a promised saving.

| Mode | Before GPU | GPU busy | GPU gaps | After GPU | Inflate | Finalize packed8 | H2D | D2H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BT score | 111.0 | 182.9 | 34.9 | 93.0 | 133.6 | 11.3 | 15.0 | 3.2 |
| BT + Firth | 114.4 | 249.4 | 135.7 | 91.9 | 133.8 | 11.3 | 13.8 | 5.5 |
| QT | 118.4 | 174.4 | 22.7 | 101.1 | 133.7 | 11.3 | 14.8 | 3.2 |

There were exactly 26 inflates per scan, one per chunk. The 26 descriptor
kernels together took 0.066–0.084 ms. The most expensive repeated device work
is decompression, already shared across traits in the same sample group.
No evidence here supports replacing the decoder or tuning descriptors first.

| Mode | H2D bytes | D2H bytes | D2H calls | One-byte D2H calls |
| --- | ---: | ---: | ---: | ---: |
| BT score | 124,338,588 | 15,500,928 | 224 | 13 |
| BT + Firth | 124,338,588 | 15,503,369 | 2,587 | 2,350 |
| QT | 124,338,548 | 15,081,973 | 186 | 1 |

Of the 2,350 one-byte Firth transfers, JAX attributes 2,326 to the compiled
chunk correction, 21 to chromosome preparation and three to unspecified work.
The six most frequent correction loops account for 1,961 such transfers.
The copies inside correction total **3.19 ms**, but 2,305 are the last
observed activity before a device-wide gap, totaling **40.26 ms** of adjacent
gaps. Adjacency is evidence for a focused experiment. It cannot establish
causality or how much of the gap an implementation can recover.

Nsight Systems 2026.1.3 in job 106619 independently recorded the same transfer
counts and byte totals in three post-warmup CUDA capture ranges. It reported
2,347 `cuStreamSynchronize` calls in the Firth range. The import reported
`CudaActivityDevice::GetNumTpcs` errors. Treat these captures as **partial**.
The device times and HLO associations above use JAX only. The instrumented
Nsight runs took over three seconds each.

### How much host work overlaps GPU execution

The Rust adapter lends immutable views of the pooled slab and metadata to
NumPy (`src/binding/engine/array_conversion.rs`, lines 54–77). The group
selection is uploaded once. Python receives one batch per call. The Firth
candidate count returns with results, after correction. There is no Python
decision per variant and no intermediate Python read of the candidate count.

The 26 calls to `transfer_compressed_batch` occupy 64.2 / 60.1 / 63.9 ms of
host time for BT / Firth / QT. Intersecting those windows with device-wide
inactivity leaves 3.4 / 20.1 / 2.1 ms outside GPU activity. Even those intervals
include runtime work and waits. For ordinary BT, `np.asarray(jax.Array)` spans
136.4 ms, of which 6.0 ms are outside device activity. For QT the corresponding
figures are 130.4 and 1.7 ms. Adding Python profiler totals to device time
would count much of the same interval twice.

The result path already bypasses slicing for full batches, combines leaves in
one `jax.device_get`, copies logical results to owned Rust buffers and transfers
those vectors into Arrow. A single tree transfer still yields multiple CUDA
copies. Returning borrowed Python allocations to asynchronous writers would
break the ownership contract. These timings give little support for moving
the whole Python backend to Rust. More
targeted experiments can isolate costs in individual calls.

### What the compiler allocated

The optimized XLA memory reports for the measured single-trait programs
(`0163`, `0505`, `0238`) each contain one 156.50 MiB FP32 genotype temporary
and one 78.25 MiB packed input for a full chunk. The BT square and variability
computations share a fused reduction, with **no second full FP32 square
matrix**. QT combines its shifted reduction with producing normalized values.
The correction module (`0509`) reports 133.91 MiB including its packed input,
with multiple ranges reused across FP64 operands. These are per-executable
memory reports. The mixed-mode process in job 106616 reported peak JAX live
allocations of about 458 MiB on chr22 and 513 MiB on chr10. The allocator
pool reached 522 MiB in both. These counters exclude some native allocations.

A full FP32 temporary scales as `4 × chunk width × selected samples` bytes.
At 100,000 samples and the same width this single array alone would be
6.10 GiB. The packed input would add 3.05 GiB before decoder workspace and
other live state. This is a size calculation. Capacity still needs measurement.

## Controlled follow-up on storage and output

In job 106619 the same GPU process alternated full chr22 scans in three
BeeGFS–tmpfs–tmpfs–BeeGFS blocks, with six hot observations per arm and mode.
The job used eight physical cores, telemetry off, unchanged inputs on BeeGFS,
the same warm cache and unchanged Parquet content for each mode. Only the
output root and the colocated trial TOML moved. The local control was verified
as tmpfs at `/dev/shm`. The first placement experiment (106617) found that
`/tmp` was also BeeGFS. Its two paths are a same-filesystem control only.

| Mode | BeeGFS median ms | tmpfs median ms | Difference of medians ms | Three block mean differences ms |
| --- | ---: | ---: | ---: | --- |
| BT score | 416.6 | 327.3 | 89.3 | 98.2, 85.6, 91.6 |
| BT + Firth | 519.5 | 431.2 | 88.3 | 90.7, 82.9, 89.1 |
| QT | 404.1 | 318.1 | 86.0 | 78.8, 84.0, 257.5 |

All nine blocks favor the memory-backed control. A slow 738 ms BeeGFS QT run
is included in the last block. Storage, directory depth, pathname resolution,
metadata operations, writes and sync policy all affect this contrast. It is
**not** a forecast of savings from optimizing Parquet or a recommendation to
put durable results on tmpfs. Never add this difference to the writer wait.

A separate syscall diagnostic (106629) traced two hot BT runs. In each,
between opening the configuration for reading and the second initial manifest
rename, the main thread made 555 `readlink`, 105 `statx`, 25 `openat`, five
`mkdir`, two `fsync` and two `rename` calls. These are counts covering the
whole setup interval. Tracing perturbs latency. A third manifest sync and
rename occurs at completion.

The **third full Parquet file** was last to reach rename in both runs.
It started its rename 57.3 and 56.0 ms after the fourth, short file reached
rename. Starting only the partial file earlier would miss the observed
straggler. Confirm this ordering with low-overhead per-file spans before
changing writer scheduling.

A high call count alone can mislead. Both `crates/output/src/paths.rs`
and the batch CLI's `crates/interface/src/cli/mod.rs` walk path prefixes,
resolving symlinks before interpreting `..`. The output manager validates
ownership again before mutation. Job 106631 compared two BeeGFS paths of
identical byte length with one versus seven pre-existing suffix directories.
The median preparation times in milliseconds for shallow versus deep were
94.0 vs 99.1 for BT, 97.2 vs 95.3 for Firth and 98.3 vs 97.9 for QT
(four observations per arm per mode, profile telemetry). The pooled medians
were 96.4 and 97.1 ms. There is insufficient evidence to prioritize a shared
path resolver or weaken revalidation. Profile repeated checks with large
trait counts separately.

## Conditions for accepting a change

1. Compare each candidate with this engine on the same input, mode, masks and
   effective settings. Require identical ordered samples, variant keys and
   alleles, row set, N, nonfinite positions, correction candidates, methods,
   convergence and failure decisions, significance calls at 0.05 and 5e−8,
   and resume/commit behavior. Check intermediate solver decisions separately
   when final output alone cannot identify a changed path.
2. Apply the existing strict absolute error limits to numeric regression checks
   and independently rerun the three upstream REGENIE gates on chr22. The
   [parity suite](regenie-parity-suite.md) and
   `tests/parity/golden_metadata.json` define the external oracle.

| Mode | BETA | SE | CHISQ | LOG10P |
| --- | ---: | ---: | ---: | ---: |
| BT score | < 0.001 | < 0.001 | < 0.020 | < 0.020 |
| BT + approximate Firth | < 0.002 | < 0.001 | < 0.003 | < 0.001 |
| QT | < 0.001 | < 0.001 | < 0.015 | < 0.015 |

Keep the [floating-point policy](floating-point-policy.md). Retain FP64 for
conditioning, outer Firth calculations, likelihood, convergence and reductions
of the FP32 inner proposal. Keep the existing packed8 rounding and allele
orientation boundaries. Include rare, constant, near-constant and missing
dosages, near-threshold decisions, 64/65 carriers, partial chunks, both sides
of a batch boundary, capacity and overflow, interrupted runs and resume.
A change to an integer or ownership path should also pass a bitwise control
using the same compiled programs.

For each experiment, use one change per branch. Compare fresh processes in
balanced A–B–B–A order with separate caches and full excluded warmups.
Keep telemetry off for timings. Pair modes, input identities, GPU, physical
cores and storage. Repeat blocks in reverse order, retain outliers and report
per-block differences and uncertainty. Record live peak memory separately
from allocator pool size, host RSS, output bytes, cache changes and failures.
Require repeatable complete-scan savings above drift and no material regression
on the other modes. Recheck small effects on a second chromosome and include
a larger-sample probe before changing memory policy. Compare external tools
only with matched scientific work, input and output contracts.

Run `just check`, `just test`, and `just docs-build` on an allocated CPU node.
For native changes add `just rust-test`. For GPU qualification run
`just slurm-gpu-test-parity-required` with the fixture directory exported.
For CUDA changes also run the decoder tests on Landau and reproduce and verify
the embedded PTX artifacts. Preserve full input validation, status precedence,
atomic publication, output ownership and cancellation in every experiment.

## Reproduction and evidence

The private worktree retains local, git-ignored evidence under `results/audit/`.
The survey uses the repository's TOML renderer, native timer, cache snapshot and
completed-output validator. Its small driver is local because the maintained
binary benchmark always selects Firth and its diagnostic runs use new processes.

| Job or path | Contents |
| --- | --- |
| `build.log`, `wheels/`, `release/` | Landau release build and exact imported code |
| `slabs/` | Read-only BGEN geometry probe, input hashes, per-chunk sizes |
| `106616/{hot,long,stage}/records.jsonl` | Raw native times, excluded runs, cache state, Parquet digest, memory and manifest paths |
| `106616/inputs.before`, `106616-measure.log` | Fifteen input digests and post-run verification |
| `106616/chr*-decisions.jsonl` | Per-chunk correction counts and signatures of the ordered decisions |
| `106617/stage/`, `106617/jax/`, `106617/hlo/` | Native timings, JAX traces, optimized HLO and allocation reports |
| `106617/windows.txt`, `106617/gaps.txt` | Device event unions and host overlap, correction-specific scalar copies |
| `106619/` | Partial Nsight reports and SQLite, parity reports, tmpfs placement log and shared output |
| `106629/filesystem.log`, `106631/depth.jsonl` | Filesystem diagnostic and path-depth control |

The three required GPU parity tests passed on the same native library against
the pinned external chr22 oracles. Independent compilations in 106616 and
106617 differed in low bits of binary statistics. On all 418,943 rows per
mode the maximum absolute binary changes for BETA, SE, CHISQ and LOG10P
were 1.64e−6, 1.23e−6, 1.27e−5 and 3.64e−6 or smaller. Other columns,
nonfinite masks and the two significance decisions matched exactly. QT
values matched exactly. See `106617/versus-hot.txt`. Cross-process variation
is also documented in the [October review](performance-review-2026-10-06.md).
Chr10 has internal repeatability checks only.

For this checkout, run the following from the worktree root on Gauss.
The scripts require the ignored release overlay built for Landau, the local
toolchain and fixture paths in `results/audit/env.sh`, and new Slurm job IDs.
They never install the measured extension into the main environment.

```bash
export GWAS_ENGINE_TOOLS_DIR="$HOME/Projects/g/.tools"
export GWAS_ENGINE_DATA_DIR="$HOME/Projects/g/data"
. tooling/server/server_env.sh
srun -N1 -n1 -w landau -c8 --gres=gpu:1 --mem=56G --hint=nomultithread --cpu-bind=cores bash results/audit/measure.sh
srun -N1 -n1 -w landau -c16 --gres=gpu:1 --mem=56G --cpu-bind=cores bash results/audit/observe.sh
srun -N1 -n1 -w landau -c16 --gres=gpu:1 --mem=56G --cpu-bind=cores bash results/audit/inspect.sh
srun -N1 -n1 -w landau -c16 --gres=gpu:1 --mem=56G --cpu-bind=cores bash results/audit/fs_calls.sh
srun -N1 -n1 -w landau -c16 --gres=gpu:1 --mem=56G --cpu-bind=cores bash -c '. results/audit/physical.sh && "$PYTHON" "$AUDIT_ROOT/depth.py"'
```

For a new checkout, build a fresh release on Landau. Use
`just bench-binary-hot-gpu tool.include_fresh_process=false tool.hot_run_count=12`
and `just bench-linear-startup-gpu` inside the GPU allocation for the standard
Firth and QT controls. For BT score render an explicit `score_only` spec using
`tooling/common/g_regenie.py`. Use the same native lifecycle timer for all three
modes, the input paths in the parity metadata and the protocol above. Do not
reuse the baseline release overlay when measuring changed code.
