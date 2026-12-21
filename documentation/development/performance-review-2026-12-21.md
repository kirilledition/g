# Warm GPU performance experiments, 21 December 2026

The first implementation from the [GPU performance plan](gpu-performance-plan-2026-12-21.md)
overlaps Parquet encoding with the scan and shortens two nested Firth loops.
The [performance guide](../public/performance-guide.md) describes the default
behavior. The study concerns a single phenotype and 2,504 samples. These
numbers cannot predict performance for biobank-scale cohorts or multiple traits.

See the [packed8 score experiments](packed8-score-experiments-2026-12-21.md)
for the subsequent investigation of genotype reductions and rounding.

## Full scans on Landau

Each trial uses a fresh output directory and times the native call through
file publication and terminal manifest completion. The two builds have
separate warm processes on the same V100 PCIe 16 GB and the same eight
physical CPU cores. The harness runs one scan at a time per GPU and reverses
the order between rounds. Each mode has two excluded full warmups per build.
The reported runs have telemetry off. All observations, including slow
filesystem calls, are retained.

The baseline is the release described in the plan, with the engine from
`9fe5dd1f`. The candidate native library has SHA-256
`2b5794d2e6bbbf313218c7d858610249f3513b5d8b3c74514fc6d31f7c2c39b9`.
Each final process has its own copy of a common compilation cache seeded
with the baseline and changed Firth programs. The CLI uses 16,384 variants
per chunk, eight Rayon workers and approximate Firth at p = 0.05 with
capacity 1,024 and batch size 512. Score-only sets `score_only` explicitly.

### Shared storage

The primary comparison uses the CLI default of four writer threads. The
eight-writer run repeats the original survey settings. The jobs experienced
different filesystem load. Compare builds within each row. The change is
the percentage reduction in the median time. The paired column gives the
median of baseline minus candidate within rounds and its interquartile range.
Positive values mean a shorter scan. Wins count faster candidate scans.

| chr22, 418,943 rows | Writers | Baseline ms | Candidate ms | Change | Paired ms [IQR] | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BT score | 4 | 523.63 | 501.94 | 4.1% | 67.9 [−46.8, 91.0] | 8/12 |
| BT + Firth | 4 | 646.61 | 546.37 | 15.5% | 74.7 [66.8, 167.1] | 11/12 |
| QT | 4 | 608.76 | 477.19 | 21.6% | 68.8 [0.7, 151.1] | 9/12 |
| BT score | 8 | 650.65 | 612.56 | 5.9% | 27.8 [−71.8, 130.2] | 12/18 |
| BT + Firth | 8 | 765.86 | 708.85 | 7.4% | 90.5 [−21.3, 160.0] | 13/18 |
| QT | 8 | 688.99 | 596.89 | 13.4% | 113.9 [1.7, 222.2] | 13/18 |

The eight-writer run (106863) overlapped a large cluster workload on BeeGFS.
One Firth pair favored the baseline by over 1.6 seconds. The wide intervals
limit how precisely we can estimate the benefit on shared storage. The
four-writer run (106873) was scheduled separately.

### Local storage control

To isolate the engine from BeeGFS latency, jobs 106870 and 106872 used
private tmpfs copies of inputs, caches, configurations and outputs. The
prediction lists referenced the copied LOCO files. Each round rotated the
order of three independently warmed processes through all six permutations.
This control uses four writers. It retains the complete file lifecycle and
does not establish durability or storage performance on a production filesystem.

| Mode | Baseline ms | Output changes only ms | Output and Firth ms | Change vs baseline | Wins vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| chr22 BT score | 267.88 | 248.64 | 242.20 | 9.6% | 11/12 |
| chr22 BT + Firth | 388.58 | 354.66 | 339.95 | 12.5% | 12/12 |
| chr22 QT | 261.54 | 238.44 | 234.81 | 10.2% | 12/12 |
| chr10 BT score | 767.84 | 744.74 | 743.36 | 3.2% | 5/6 |
| chr10 BT + Firth | 1,169.33 | 1,146.54 | 1,087.64 | 7.0% | 6/6 |
| chr10 QT | 740.59 | 723.18 | 707.52 | 4.5% | 6/6 |

Only the BT + Firth mode runs the changed solver. Differences between the
two candidate columns for BT score and QT indicate run-to-run variation.
One combined BT score scan on chr22 was slower than its baseline by 1.35 s.
Across the 12 Firth rounds the solver change alone saved a median 11.37 ms
per pair (middle 50% from 6.93 to 15.58 ms), winning 11 times.
On chr10 the solver saved a further paired median 55.27 ms and won all
six rounds. The chr10 workload increases the number of variants to 1,515,830 while
holding the cohort size fixed.

## Why these changes

**One independent encoder per part.** With one phenotype, a worker receives
the first chunk immediately. The bounded channel fits the eight chunks and a
final message carrying the checked commit ranges and final filename. Until
that message arrives, only a hidden staging file can exist. After the seal,
the worker appends the footer, closes Parquet and renames the file atomically.
Each subsequent file can start on another worker. In a shared pool, the
producer sends a complete batch before dispatch so a worker cannot wait on
a producer blocked by another phenotype. An interruption seals the tail.
An abort drops it and waits for workers. Sealed files remain recoverable.
The publication format, compression, row groups and schema are unchanged.

The first writer-only prototype (106854, ten hot pairs per mode) saved a
paired median 42.8 ms for BT score, 47.0 ms for Firth and 35.9 ms for QT.
The separate profile run (106865, six scans per mode and build) estimates
the final wait by subtracting terminal manifest time from finish time
per scan. With the output changes the median fell from 142 to 100 ms for
BT score, 114 to 54 ms for Firth and 138 to 79 ms for QT. The median cost
of enqueueing all 26 chunks stayed below 0.2 ms. Worker totals exclude
waiting for chunks. They overlap device execution.

**One initial manifest publication.** Command and runtime metadata join
the initial running manifest after compatibility checks. Initialization
no longer has to read, serialize, sync and rename it a second time. Effective
configuration is still written before workers start. See the
[resume contract](../public/resume-and-manifest.md) for partial failures.
In a separate profile run (106875), comparing the early streaming writer
with the final writer, median paired time saved in native preparation was
5.75 ms for BT score, 29.98 ms for Firth and 30.89 ms for QT. The final
writer won 5, 7 and 7 of 9 rounds respectively. This stage also covers
other preparation work. Filesystem variance prevents attributing those
numbers to the removed manifest operation alone.

**Shorter nested Firth loops.** Under vectorization an outer loop can
evaluate a branch for a finished lane and later discard its result. On the
CUDA component path, such lanes now get zero budget inside pseudo-logistic
iteration and Newton step halving. Their neighbors keep the same scores,
step limits, failure handling and convergence criteria. CPU solver policy
is unchanged.

A competing implementation grouped two inner iterations with a guard.
In job 106798 both candidates reduced scalar device-to-host transfers
attributed to correction from 2,326 to 1,957. The paired-step candidate
still had 16,773 device events versus 15,846 for the zero-budget candidate
and 17,060 for the baseline. In 20 exploratory BeeGFS rounds (106848),
the medians were 601.0 ms for baseline, 606.9 ms for paired steps and
575.2 ms for zero budgets. Grouping steps also increased peak live JAX
allocation from 480.2 to 537.6 MB. We discarded that implementation.
The zero-budget variant used 480.6 MB. The full-scan comparisons above
provide stronger evidence than a change in transfer count alone.

## Correctness and reproduction

Each retained run passed the completed-output validator and produced
a stable Parquet digest per process and mode. The comparison checks every
distinct result against the baseline using ordered parts, row groups,
footer metadata, manifest content except for the per-trial config path,
all non-statistic columns, nonfinite positions, the project tolerances and
significance at 0.05 and 5e−8. The Firth runs on chr22 have 17,938 corrected
variants and zero failures. Independent compilations in 106848 and 106854
showed differences of at most 4.37e−5 in CHISQ and smaller absolute changes
in BETA, SE and LOG10P. Decisions matched exactly.
With matched caches, the baseline and candidate produced byte-identical
Parquet results on both chromosomes in all three modes, including 62,875
Firth corrections and no failures on chr10.

### Memory observations

The local chr22 job recorded 538 MB peak live JAX allocations in all three
processes. In the local chr10 job this peak rose from 538 to 666 MB in the
combined process during a score-only scan. The allocator pool rose from
547 to 1,084 MB. The four-writer BeeGFS run also reached 671 MB live for
the candidate versus 547 MB for baseline. With eight writers both builds
reached 671 MB. The high water marks are process-wide. Host peak RSS varied
as well, from roughly 1.1 to 1.3 GB for the four-writer comparison.

A repeat on chr10 with only BT score, reversing the initial build order
(106881), reached 538 MB in both processes across 12 hot pairs. Baseline
took 751.31 ms and candidate took 720.16 ms at the median. All 12 pairs
favored the candidate. The additional 122 MiB seen in the first comparison
did not recur in this repeat. Allow for variability in peak memory when
sizing larger workloads.

### Validation

On the final native library, the three external REGENIE chr22 gates and
four mixed-lane solver tests, including the two native CUDA cases, passed
in job 106871. Chr10 uses internal comparisons. Rust tests cover identical
file bytes for streamed and buffered parts, interrupted tails, worker
failures during finish and abort, and metadata refresh on resume.

In the two exploratory jobs 106848 and 106854, the harness tried to switch
logging policy after the hot rounds. The process rejected that change. All
hot rounds completed, and later profiles ran in separate processes. In
106871 a post-test check looked for reports one directory too high. All
three reports were subsequently checked against the final library hash.

For reproduction, use the [survey protocol](gpu-performance-plan-2026-12-21.md#reproduction-and-evidence)
with separate processes per revision and logging policy. Use the same
compiled programs where possible. Switch only the native library to isolate
output and only `scalar_approx.py` to isolate Firth. Retain hot timings apart
from profile runs. The local evidence bundle contains the drivers, raw
records, profile summaries and trace counts. The temporary local input and
output copies are removed after comparison.
