# BGEN SIMD audit and measurements, 21–22 December 2026

The manual CPU SIMD in the maintained engine is confined to the Rust
BGEN reader. Its four operations are diploid flag checking, probability
validation, dosage decoding, and packed8 copying with statistics. The
reference for this comparison is `07505653`, with the same engine as
`37601fca`. The GPU score and Firth algorithms are unchanged.

## Reproduced defect

In an all-present diploid unphased eight-bit row, a pair such as
`[255, 1]` used to fail a full dosage read but pass a direct dosage read
when sample filtering excluded the pair. The regression fixture failed on
the original reader. A fresh GPU compatibility scan already rejected this
input. Direct reads and CPU dosage runs could bypass that scan.

For nonempty contiguous selections the decoder checks selected pairs and
the vector validator checks both discarded ranges. For indexed selections
the validator checks the entire row once in file order. Gathering then uses
a checked array index per selected pair. A corrupt pair invalidates the
row even if the sample is excluded. The indexed path reports the same
normalization failure as the contiguous path. Very small subsets can pay
more for validation because the work now includes all file samples.

## How to review the arithmetic and memory accesses

- `crates/genotype/src/bgen/simd.rs` checks lengths and CPU support and
  supplies the scalar fallback. A build with `target-cpu=native` still needs
  compatible hardware. A portable x86-64 build can select AVX2 at runtime.
- `simd/avx2.rs` takes full 32-byte blocks from Rust slices. A block holds
  16 probability pairs. Two unaligned eight-element stores fill disjoint
  halves of a 16-element dosage array. The copy path uses a safe slice
  copy. A rejected row can be partially written and must be discarded.
- For unsigned bytes `p0` and `p1`, multiplying by adjacent signed weights
  `[1, 1]` gives a sum from 0 to 510. Bit eight is set exactly for sums above
  255. The validator ORs these bits across blocks. The dosage kernel checks
  them before computing `raw = 510 - 2*p0 - p1` with weights `[2, 1]`.
  The weighted sum cannot exceed 765, even on malformed input. Both
  multiply-adds therefore fit signed 16-bit lanes without saturation.
- The decoder widens the low and high halves in sample order and multiplies
  by the same rounded FP32 reciprocal as the scalar path. Zero counts use
  `raw == 0` and alternate counts use `raw >= 383`. The moments are integer
  sums converted to FP64 once per row.
- Each square lane accumulates at most `2 × 510² × 4096 = 2,130,739,200`.
  The signed 32-bit limit is 2,147,483,647. Compile-time checks cover this
  bound, the count lanes and divisibility of the flush interval by four.
  The copy loop handles four vectors per group to keep the main copy and
  summary loop together. Disassembly of an earlier version showed a
  separate bulk copy before the reduction. At most three vectors remain
  after the last group, followed by at most 15 scalar pairs.
- The packed8 copy operation still requires a completed compatibility
  check and stable input. It does not independently detect an obsolete
  validation marker. The existing cache uses file identity and metadata.
  Do not modify input in place during a run.

## Verification

Run the permanent tests with an allocated CPU node and the project Rust
toolchain.

```bash
cargo test -p g-genotype --lib -- bgen::simd eight_bit_dosage_rejects
cargo test -p g-genotype
```

The tests use the implicit third probability as an independent oracle for
all 32,896 valid and 32,640 invalid byte pairs. Every pair appears in one
rotating vector lane and in the scalar tail. Initialized guards detect
writes outside unaligned slices. Checks cover both sparse policies, exact
FP32 bits, moments, copy order, all 256 flag bytes at 33 positions, all row
lengths from 0 through 129, and rows spanning multiple maximum reductions.

The local AddressSanitizer runs on x86-64 used isolated copies of the SIMD
module with exact-size allocations and all 32 starting offsets. The expanded
run also tried every pair in **each** of the 16 vector lanes and the tail.
A separate test build forced scalar dispatch. Jobs 107054 and 107111 passed.
These checks are limited to the module and the tested x86-64 hosts. They do
not establish native execution on a non-AVX2 or ARM processor.

## Host measurements

Warm comparisons use two separate reader processes with eight physical
Xeon Silver 4210 cores and eight Rayon workers. Each process opens the same
1KG chromosome 22 with 2,504 samples. The harness rotates offsets, shuffles
cases, reverses process order between rounds and discards two warmups.
It compares genotype and statistics checksums on the first and last blocks
outside the timer. Times include decompression where applicable, allocation,
selection, decoding, statistics and return of the batch.

| zlib dosage, 16,384 variants | Original ms | SIMD ms | Median time saved | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| All samples | 49.44 | 47.73 | 3.5% | 15/20 |
| Contiguous middle half | 34.26 | 32.35 | 5.6% | 18/20 |
| Every second sample | 48.06 | 43.28 | 9.9% | 17/20 |
| Exclude every 97th sample | 76.65 | 67.85 | 11.5% | 18/20 |

In the same job (107078), full-sample host packed8 changed from 20.32 to
20.44 ms. Selection in the indexed packed8 path remains scalar. In a
separate uncompressed control (107123 and 107130), the full-sample
16,384-variant dosage read was 6–11% faster across three trials. Results
for smaller batches were inconsistent. For example, full-sample packed8
at 4,096 variants ranged from 22.8% slower to 12.0% faster, with a 7.0%
gap between two baseline processes. The contiguous half dosage case at
4,096 varied from 15.6% slower to 1.2% faster. All 32 comparisons of first
and last blocks matched within every trial.

On isolated 2,504-sample rows (107111, native build, 32 alternating
rounds), validation changed from 143 to 46 ns and dosage without sparse
counts from 1,156 to 561 ns. Packed8 copy with sparse counts changed from
305 to 311 ns. The generic x86-64 build on the same AVX2 host regressed
8.3% for the 100,000-sample copy without sparse counts. These timings
measure individual kernels and cannot predict an application speedup.

## Warm GPU scans

Two Landau jobs compared the same release builds on a V100, eight physical
CPU cores and four writers. The benchmark used the [same lifecycle and
output checks](performance-review-2026-12-21.md) as the previous study.
Each process had its own JAX cache. Each mode had two excluded warmups
followed by eight measured scans per build, except the second missing-call
trial, with four rounds and an extra copy of the baseline. The second
job reversed the starting order. The job IDs are 107135 and 107206. Rows show median wall times through
publication for 418,943 variants, including any delays. Compare builds
within each job. The inputs used private tmpfs copies.

- **Original zlib** uses device decompression and bypasses host AVX2
  dosage and packed8 copy routines in the warm path.
- **One missing call** changes the first sample of the first variant to
  missing, with both probability bytes zero. This triggers host dosage
  delivery for the scan. Rows with missing calls still use scalar handling.
- **Uncompressed** keeps all probability blocks unchanged after inflation
  and exercises the host packed8 path.

| Input | Mode | First job, original → SIMD (ms) | Repeat, original → SIMD (ms) |
| --- | --- | ---: | ---: |
| Original zlib | Binary score | 255.6 → 264.4 | 240.6 → 239.9 |
| Original zlib | Binary + Firth | 344.3 → 348.1 | 334.7 → 330.2 |
| Original zlib | Continuous | 242.4 → 247.0 | 232.3 → 230.7 |
| One missing call | Binary score | 1,242.9 → 1,325.2 | 1,304.8 → 1,132.6 |
| One missing call | Binary + Firth | 1,257.2 → 1,281.8 | 1,233.3 → 1,202.0 |
| One missing call | Continuous | 1,278.6 → 1,297.1 | 1,288.6 → 1,226.7 |
| Uncompressed | Binary score | 573.3 → 576.1 | 521.5 → 521.6 |
| Uncompressed | Binary + Firth | 677.0 → 635.3 | 615.2 → 636.0 |
| Uncompressed | Continuous | 580.0 → 563.5 | 534.7 → 532.1 |

The two builds produced byte-identical Parquet files for the original and
uncompressed inputs. On the missing-call input, the first job had binary
differences up to 0.00000892 in BETA and 0.0000327 in CHISQ, within the
existing tolerances. The second job reproduced the same output bytes in
the candidate and both baseline processes. The baseline itself varied
between jobs. The available evidence does not isolate the cause. Across
the tests, support, row order, correction methods, statuses, all 17,938
Firth corrections and decisions at 0.05 and 5e−8 agreed.

A separate reader comparison (107208) checked the entire missing-call
fixture before GPU transfer. All 26 chunks matched byte for byte in both
statistics policies, including the padded final batch. The comparison
used little-endian FP32 dosage bytes and the Rust debug representation
of the statistics. This isolates the host decoder from downstream
floating-point variation.

There was no added persistent SIMD buffer. With the missing-call input,
peak process RSS was higher in the candidate in both jobs (about 2.9
versus 2.3 GiB). Peak live JAX allocation was equal in the first job and
870 versus 744 MB in the second. These process-wide peaks include other
stages. The measurements do not identify which stage caused the difference.

The retained change fixes validation, narrows unsafe memory access and
improves dosage reader throughput. GPU results vary with the input and
the run. Do not extrapolate kernel improvements to the default GPU scan.

## Next places to measure

1. **Arrow metadata in `crates/output/src/chunk.rs`.** The validated metadata
   store already contains contiguous UTF-8 and offsets. Measure copying each
   text span once and subtracting its starting offset in a vectorizable loop.
   Check empty strings, Unicode, slices starting in the middle of the store
   and the signed Arrow offset bound. Prior chr22 profiles (106875) spent
   about 19 ms summed across writer threads constructing metadata arrays.
   These are aggregate worker times. Wall-clock savings depend on overlap.
2. **Device status and INFO in `crates/genotype/src/preprocess.rs`.** Test an
   auto-vectorized OR of status words on the common success path, with a
   scalar search for the first error only when needed. For INFO, preserve
   FP64 division order, null positions and monomorphic handling. These
   operations run after compressed GPU delivery.
3. **Rows with missing calls in `bgen/decode/variant_major.rs`.** Benchmark
   long runs of present calls mixed with scalar checks at missing positions.
   Merge integer summaries before scaling. Verify missing flags, zero
   stored probabilities, all-missing rows, imputation and selected order.
   The single missing call in the GPU control tests route selection. A
   missing-heavy workload needs its own benchmark.
