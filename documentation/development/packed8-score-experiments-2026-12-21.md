# Packed8 score experiments, 21 December 2026

## Decision

Keep the current packed8 score kernels. The fastest prototype saved 9.1%
on a full chr10 binary score scan, but changed which variants were testable
in controlled cases. Replaying sensitive chunks missed large absolute
errors under strong signals. The version with matching Parquet bytes
showed no repeatable full-scan benefit. No engine change from this study
is enabled.

This follows the [first two optimizations](performance-review-2026-12-21.md).
The baseline for every comparison here is `37601fca`, including the
streaming writer and the shorter Firth loops. Reductions below are changes
in median time relative to that baseline. The experiment uses the
[existing acceptance criteria](gpu-performance-plan-2026-12-21.md#conditions-for-accepting-a-change)
for precision, output and decisions.

## What the GPU actually reads

For each selected sample let `x = 510 - 2 * p0 - p1`, an integer
from 0 to 510. Compressed packed8 input already provides
`S = sum(x)`, `Q = sum(x²)` and the selected sample count `N`.
These device summaries remain live through materialization for status
validation and output. No extra FFI call or host transfer is needed to use
them inside a score kernel.

For the binary test, a variant has constant dosage exactly when
`Q == (S // N) * S`. For positive N, `Q >= S² / N >= floor(S / N) * S`.
Equality in the first bound requires identical dosages, which also give
equality in the second bound. The implementation can compare two uint64
vectors without forming either `N * Q` or `S²`. The largest product is
bounded by `260100 * N`. Orientation cannot change the answer. This shortcut
does not replace the per-sample Bernoulli weighting.

The original BT executable already combines its variability check with
the weighted sum of squares. It also reads the first dosage of each row
from the decoded matrix. Removing that dependency allows XLA to fold the
weighted reduction into decoding. That change affects the reduction order
even if the source expression for the weighted sum stays the same.

For QT the original implementation already uses Q directly for rows without
an allele shift. For shifted rows, the mathematical expression
`(Q + 260100 * N - 1020 * S) / 65025` loses information about FP32 rounding.
For example, [two distinct triples](performance-review-2026-09-23.md#scope-decisions)
have equal S and Q and different rounded shifted norms. Every QT candidate
kept the original shifted FP32 computation.

## Isolated score kernels

On a V100 PCIe, each synthetic chunk has one trait, three covariate
coordinates including the intercept, and a fourth score coordinate. The
projection operands are synthetic. Full-size inputs here measure kernel
throughput. They do not represent a complete study with 100,000 participants.
Job 106887 used the engine's `float32` matmul precision, x64 enabled,
32 shuffled rounds of ten submissions each, and waited for device completion.
An earlier exploratory run with the environment's default matmul precision
generated different GPU code and is excluded.

| Samples × variants | BT baseline µs | BT moments µs | BT fused µs | QT baseline µs | QT fused µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,504 × 16,384 | 924 | 735 | 295 | 587 | 216 |
| 25,000 × 2,048 | 1,154 | 905 | 577 | 772 | 459 |
| 100,000 × 512 | 1,141 | 900 | 582 | 850 | 492 |

The fused implementation reduces each of the four projection coordinates
directly over the sample axis. BT also uses the integer variability test.
For the first shape, the compiled BT temporary allocation fell from
168,591,912 to 113,192 bytes and QT from 168,559,136 to 196,904 bytes.
The full decoded matrix disappeared. These figures describe compiled score
temporaries only. Reading the two probability bytes as a single uint16
had little impact on the baseline QT time at the first shape.

## Full scans and failure cases

The primary trials used the same release library for all builds, separate
processes, private compilation caches seeded from the preceding study,
two excluded warmups per build and mode, and rotating execution order.
Each scan wrote a fresh output through terminal manifest publication using
four writers. Inputs and outputs were on local tmpfs. One GPU was allocated
per job, with the process pinned to eight physical CPU cores on Landau.
The workload was the full 2,504-sample 1KG fixture, with age, sex, LOCO,
16,384 variants per chunk and approximate Firth at p = 0.05.

| Unguarded prototype | Baseline ms | Fused ms | Reduction | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| chr22 BT score | 239.74 | 222.28 | 7.3% | 6/6 |
| chr22 BT + Firth | 331.95 | 328.38 | 1.1% | 4/6 |
| chr22 QT | 229.09 | 224.02 | 2.2% | 4/6 |
| chr10 BT score | 727.59 | 661.53 | 9.1% | 6/6 |
| chr10 BT + Firth | 1,065.99 | 1,049.46 | 1.6% | 4/6 |
| chr10 QT | 694.95 | 655.30 | 5.7% | 6/6 |

In jobs 106888 and 106889, the 418,943 chr22 and 1,515,830 chr10 rows
matched in order and content within the project's absolute limits. The
checks included nonfinite positions, correction methods and statuses,
significance at 0.05 and 5e−8, row groups, metadata and manifests. All
17,938 and 62,875 Firth corrections matched, respectively. The largest
absolute change in CHISQ was 0.000662 for score-only BT on chr10.
Using only the moment shortcut on chr22 saved a paired median 4.26 ms
in BT score and 1.11 ms with Firth in six rounds.

### A counterexample to accepting the faster implementation

Job 106890 used 512 packed rows per shape with 16 distinct background
numerators from 0 to 510, eight perturbations per background and carrier
counts of 1, 5, 64 and 65. The design included an intercept and two
covariates. The BT weights were 0.25. The protocol compares each
candidate with the same original compiled score path on each shape.
A change in which statistics are finite is a failure regardless of magnitude.

| Samples | BT correction codes changed | QT finite beta masks changed |
| ---: | ---: | ---: |
| 2,504 | 55 | 1 |
| 25,000 | 52 | 54 |
| 100,000 | 58 | 66 |

For example, at 2,504 samples a background numerator of 64 with five
observations at 66 changed the BT validity decision. Even replacing
only the constancy predicate changed the standard error from 128 to
124.17824 on a row with 64 observations at 65 and all others at 64.
The small residual variance is the difference of two nearly equal FP32
quantities. A change of reduction order can dominate that difference.
These tests measure compatibility with the baseline. They do not establish
which answer is closer to a high-precision oracle.

## Recovery experiments

One approach reran the original matrix path for a whole chunk when a
projected residual was small relative to its norm, near the configured
variance floor, or when a result was close to a decision threshold.
All stress cases matched exactly in job 106891. The first guard used
a residual fraction of 1/8, twice the variance floor, and windows of
5e−5 and 2e−4 in LOG10P at 0.05 and 5e−8. These windows only selected
the reference algorithm. They did not change a significance threshold.

On chr10 (106892, eight rounds), medians changed from 725.38 to 718.18 ms
for BT score, 1,051.78 to 1,067.30 ms with Firth, and 689.76 to 696.09 ms
for QT. A separate JAX trace (106893) counted 34 BT and 40 QT matrix
replays in 93 chunks. Each mode made 93 device-to-host scalar copies in
the score module. The actual copies took about 0.13 ms per mode in total.
The trace cannot attribute the full end-to-end difference to copy time.

A second approach kept the moment test and placed an XLA optimization
barrier on the decoded BT matrix to keep its weighted reduction separate.
The barrier is a compiler constraint. It requires no new host decision.
In job 106900 the BT kernel dropped from 902 to 895 µs at 2,504 samples,
1,145 to 1,128 µs at 25,000 and 1,127 to 1,116 µs at 100,000. These
comparisons use their own interleaved baseline. Changing the way the first
dosage was read, using a min/max test, or reshaping the sample axis failed
to preserve the same FP32 outputs throughout the probes.

We also tried a narrower replay guard with a minimum residual fraction of
1/16 and LOG10P windows of 1.5e−5 and 1e−4. No numeric tolerance used to
accept an output was changed. These are empirical replay criteria. Passing
a selected set of examples cannot certify the guards for all inputs.

| chr10, 12 rounds (106914) | Original ms | Barrier ms | Barrier wins | Narrow guard ms | Narrow guard wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| BT score | 717.23 | 719.04 | 5/12 | 706.31 | 6/12 |
| BT + Firth | 1,047.46 | 1,075.27 | 1/12 | 1,046.45 | 7/12 |
| QT | 686.14 | 691.19 | 5/12 | 694.43 | 2/12 |

The barrier produced byte-identical Parquet digests on chr10 in all
three modes. QT in that build was unchanged and measures timing noise.
The paired median BT saving with the narrower guard was 2.80 ms, with
the middle 50% of observations from −5.75 to 25.20 ms. Process-wide peak
live JAX allocations were 538 MB for the baseline, 564 MB for the barrier
and 672 MB with the narrower guard. Other cluster jobs used the second
GPU during some of these runs. Only paired comparisons are meaningful.

The barrier and the narrower guard matched the baseline in all 54 field
comparisons across the three stress shapes (106934). The latter can use one sensitive
row to select the original computation for every other row in a chunk.
An empty search for differences ended that wrapper with a nonzero status
after every check had completed. The next comparison ran separately.

### Deferring the decision

In job 106953 the revised score-only and QT paths submitted an asynchronous
copy of the replay flag, kept the original input alive, and checked the
flag at materialization. The solver needs BT decisions before materialization,
so the Firth path remained unchanged in this experiment.

| chr10, six rounds | Original ms | Deferred ms | Deferred wins | Narrow deferred ms | Narrow wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| BT score | 716.71 | 709.84 | 5/6 | 696.22 | 6/6 |
| QT | 687.51 | 694.35 | 1/6 | 693.95 | 0/6 |

The narrow deferred BT prototype saved a paired median 20.84 ms, with
the middle 50% from 14.22 to 26.11 ms. Its process reached 806 MB of
peak live JAX allocations versus 538 MB for the original. The wider
guard reached 840 MB. Each process ran both BT and QT. These high-water
marks cannot be assigned to either kernel individually. The resulting
Parquet digests matched the respective in-kernel guard on chr10.

### Strong signals without nearly constant neighbors

Job 106984 isolated high-signal rows so a different row could not
trigger a replay and hide their sensitivity. The synthetic design used
an intercept, two covariates, a centered step signal projected off the
design, and a range of dosage contrasts and sample proportions. A zero
dosage filled unused rows. This is an arithmetic test of score kernels,
separate from null-model fitting.

At 2,504 samples both guards let ten BT score rows exceed the 0.001 BETA
limit. The maximum difference was 0.0074463. With numerator zero in
the first half and one in the second half, the reference beta was
−1020.0038452 and the fused result was −1019.9996948. The deferred
versions returned the same differences and requested no replay. At
25,000 samples even the wider guard showed a maximum CHISQ difference
of 0.84765625 against the BT score limit of 0.020. For QT the maximum
CHISQ difference was 0.076171875 against a limit of 0.015 at that size.
At 100,000 samples the maximum BT CHISQ difference reached 3.88671875.
A guard based only on small residual fractions and distance to p-value
thresholds cannot ensure the required absolute accuracy.

## What would justify revisiting this path

The potential saving comes from avoiding the full FP32 matrix and its
subsequent reads. A new implementation needs a way to preserve the
reference projection and weighted reduction order, or a validated bound
on the induced error in every final statistic. Compare isolated strong
signals, nearly constant variants, and mixed chunks separately before
timing scans. Include the possible replay cost and the lifetime of the
packed input in memory measurements. A simple substitution of the exact
integer test or another choice of empirical windows is insufficient.

## Reproduction

The local evidence bundle includes Python overlays as patches, diagnostic
drivers, raw JSONL records, verification logs, JAX traces, compiled HLO,
and the measured allocation sizes. Use the [GPU survey setup](gpu-performance-plan-2026-12-21.md#reproduction-and-evidence)
and the local run notes for driver arguments. The probes require the
release extension from the baseline and the same fixture data for full scans.
No inputs or Parquet result files are included in the archive.
