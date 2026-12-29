# Performance Guide

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft; guidance, not a benchmark guarantee | CPU and GPU Step 2 implementation as of 2026-12-29 | Public user docs |

Performance depends on genotype format, trait mode, phenotype count, BGEN
decode cost, host-device transfer, JAX compilation, Parquet writing, storage, and
cluster placement. Treat numbers from one machine as local evidence, not a
portable guarantee.

## What To Check First

1. Confirm you are running on the intended node.
2. Confirm JAX sees the intended device:

   ```bash
   uv run python -c "import jax; print(jax.devices())"
   ```

3. Confirm the statistical modes are comparable. Compare score-only to
   score-only, and approximate Firth to approximate Firth with the same
   threshold.
4. Check whether the run is dominated by BGEN decode, host-device transfer,
   JAX compute, or output writing before changing knobs.
5. Use telemetry/profile output from the same command shape you intend to tune.

## Common Bottlenecks

| Symptom | Likely first checks |
| --- | --- |
| GPU visible but little speedup | Single phenotype, small chunks, BGEN decode, host-device transfer, or output may dominate. |
| First run slow but repeated work faster | JAX backend initialization and compilation are likely visible. |
| Occasional multi-second pauses on a warm GPU with BeeGFS | Check for spikes in major page faults when another job on the host [reads the same native library](../development/gpu-architecture-review-2026-12-23.md#concurrent-native-library-verification). Schedule external checksum tools outside the scan. |
| Approximate Firth much slower than binary score test | Candidate density from `--pThresh` and Firth solver work dominate. |
| Output stage slow | Storage throughput and writer threads. |
| Resume startup slow | Manifest validation and strict chunk reconciliation. |

Binary score-only runs prepare only the null-logistic and score state. They do
not pay the chromosome-level null-Firth fit, full-null deviance, or Firth-state
memory cost; those operations are exclusive to approximate-Firth runs.

Quantitative kernels reduce squared shifted dosages on the selected device to
preserve rare-allele variance in large cohorts. This adds reduction work to the
native-summary path; raw moments alone cannot safely reconstruct that variance.
Unshifted variants continue to use the supplied native sums of squares.

For quantitative packed8 data the decoder looks up one binary64 dosage for
each weighted byte sum. The table uses the same division by 255 as the
scalar calculation. CUDA projects four trait rows at a time, keeping
the same matrix height when a panel gains or loses traits. The previous
eight-row CUDA policy can round matrix products differently. Finish a
partial quantitative GPU run with its original build or choose a fresh
output directory. CPU quantitative runs retain their previous resume policy.

Covariate preparation uses `float64` conditioning and QR once per aligned
sample group. Quantitative analysis uses `float64` for the basis, residuals,
decoded dosages, moments, score operands and four association statistics.
One dense dosage matrix needs `8 × samples × variants in the block` bytes.
For 100,000 selected samples and 1,024 variants this is about 781 MiB, before
temporary arrays. Raw packed bytes and integer probability sums retain
their original widths. The four uncompressed QT result fields take 32 bytes
per trait and variant. A smaller variant block can help when migrating a
memory-constrained run. Measure peak memory and warm time on the actual
build. Estimates from the previous quantitative precision may differ.

For each distinct sample group with `N` participants and `k` covariate columns
including the intercept, the variance check retains a centred design, column
norms and the triangular QR factor. Together they require
`8 × k × (N + k + 1)` bytes, about 22.9 MiB for 250,000 people and 12 columns.
The group and chromosome states share these arrays. The admission check
includes them in the 64 MiB combined state limit. An affected tile may
therefore carry fewer groups. The check does not remove participants.

Binary preparation stores its final conditioned design
in `float32` and pays the QR cost during group preparation.
Its chromosome-level null fit uses `float64` safeguarded Newton arithmetic;
per-variant score computation remains `float32`. Firth runs transfer four
`float64` association fields for every row, adding 16 raw bytes per row
compared with score-only runs. Compressed part sizes depend on the data.
Group conditioning, QR, rank evaluation, and quantitative residual preparation
run as compiled programs. Groups with matching sample, covariate, and phenotype
counts can reuse those programs. A new shape still pays preparation compilation;
rank validation and binary intercept validation retain their existing errors.
Binary scoring also checks whether dosages vary across samples. The decoded
path carries that check through its existing sample tiles; the materialized
path performs a per-variant comparison reduction.

For CPU score-only runs on BGEN dosages, the decoder computes statistics
and imputes missing calls before rounding the matrix to the same binary32
values consumed by JAX. Each queued block owns its result. The decoder
retains a private binary64 workspace across blocks. Faster production can
raise peak host memory because more blocks overlap. On a Ryzen 7 9800X3D
with 2,504 samples and 16,384 variants per block, process peak RSS rose
from about 1.7 GiB to 2.3–2.5 GiB. Check the allocation and reduce `bsize`
when memory is tight. CPU approximate Firth retains its previous conversion
path, and quantitative association keeps binary64 dosages.

For packed8 binary input, approximate Firth retains the packed chunk and decodes
only selected correction rows. It avoids keeping a full float32 dosage matrix
alive through scoring and correction; correction capacity and sample count
still determine the selected matrix size. The float32 decoding boundary and
statistical formulas are preserved. On the large synthetic fixture in the
[profiling review](../development/performance-review-2026-09-24.md), process-
lifetime peak live JAX allocation fell by 27%; allocator pool reservation did
not fall. This is a workload-specific memory result, not a speed guarantee.

CUDA Firth batches exclude inactive lanes and successful pseudo-stage lanes
from subsequent solver work. Within a batch, a finished variant can otherwise
keep an inner loop running for its neighbors. The CUDA path gives those
discarded updates zero pseudo-logistic iterations or line-search attempts.
Active variants retain their configured limits, precision and convergence
checks. Benefits depend on candidate density and fallback frequency.
When capacity is twice the batch size and the dense and compact streams
each fit one nonempty batch, the GPU path dispatches both together if
every sparse fit stays within the compact carrier limit. All samples then participate
in each dense fit, so the excluded samples contribute exactly zero deviance.
A sparse fit above the limit still uses the full-width masked calculation.
Larger streams use the usual spill handling. This optimization is
independent of the number of phenotype groups.

## Cold, Warm, And Hot Runs

Do not compare timing modes as if they measured the same thing:

| Mode | Includes |
| --- | --- |
| Cold process | Python process startup, JAX backend initialization, first compilation, BGEN decode, compute, and output. |
| Warm JAX cache | New process startup plus cache lookup/reuse when persistent cache entries match. |
| Hot same process | Already-live Python process, JAX backend, and compiled functions for compatible shapes. |

Use cold-process timing for batch-job wall-clock expectations. Use warm-cache
or hot same-process timing only when that is the workflow being measured.

Fresh GPU compilation can choose different vendor matrix kernels, changing low
floating-point bits as well as runtime even with identical source and inputs. Record
software versions, device details, and compilation-cache provenance when
comparing results. The [profiling review](../development/performance-review-2026-09-24.md)
includes controlled replay that separates this variation from a decoding change.

The [October architecture review](../development/performance-review-2026-10-06.md)
measured 3.69–6.50% lower warmed full-scan time on chromosome 22 workloads with
distinct phenotype sample masks. Those comparisons include output writing and
match every output bit. Independent binary compilations still show the vendor
kernel variation above; these measurements do not establish a binary scan
speedup or a guarantee for other cohorts or hardware.

Explicit resumes that have no pending output still perform input and committed-
output validation, then finish without initializing JAX or a device backend.
In the same review's completed-run comparison, median fresh harness-process
time fell from 13.49 s to 1.08 s. This measures completed resumes with warm
filesystem caches; unfinished scans still need their normal compute runtime.

For several compatible production scans, use the native batch command to make
the hot same-process path explicit:

```bash
uv run --no-sync g batch \
  --config chromosome_21.toml \
  --config chromosome_22.toml
```

Batch mode constructs every frontend config and checks output-root and
process-policy compatibility before starting. Run-owned input, output, and
resume preflight remains per entry. The process reuses JAX/CUDA state, compiled
executables, and verified BGEN indexes. Shape changes may compile an additional
executable, so group configs with stable shapes when throughput is the priority.

On one RTX 4080 SUPER with the 1KG chromosome 22 fixture (2,504 samples,
418,943 variants), three quantitative scans took 3.10 s as separate
processes and 1.32 s as one batch. A quantitative scan, a binary score scan
and a binary approximate-Firth scan took 3.64 s and 2.24 s respectively.
These are local medians of two groups per method in A–B–B–A order after
warming a shared disk cache. They include process startup, output and exit.
Each scan used its own output directory. The optional resident cache was
disabled. Measure the entire series when deciding whether to use batch mode.

Approximate-Firth chunk executables specialize on correction settings and
prepared chromosome operands. Changing only the null-logistic or null-Firth
fitting policy can rebuild the chromosome state without compiling another
otherwise identical chunk executable. Changing correction solver settings or
candidate geometry can still compile a separate executable. This reduces
repeated setup work across compatible scans; it does not make an already
compiled chunk kernel faster.

The process-local BGEN cache tracks up to eight files, including files
still under observation, with one open descriptor per file. All retained
indexes together have a 256 MiB estimated allocation budget. When either
limit is reached the cache evicts the least recently used sources or indexes
as needed. Larger individual indexes remain usable without retention.
The cache holds no mapping or genotype payload.
Each open still validates the source and creates its own mapping. Matching
device, inode, size, modification time, and change time permit index reuse,
including through path aliases. An index remains reusable after the previous
reader closes. This helps when a process alternates between files
whose indexes fit together. A single pass over distinct files or a new CLI
process still pays the indexing cost. Allocator bookkeeping and retained free pages can make process
RSS larger than the cache's allocation budget.
Before admitting an index, the cache observes an unchanged physical identity
for at least two seconds using a monotonic clock, then reparses the source.
This avoids stale reuse when filesystem timestamps have only second precision.
Each file has its own observation interval. Runs proceed without waiting
for the interval to expire.

In the [September 2026 measurements](../development/performance-review-2026-09-23.md),
repeated hot binary scans took 11.8% less time on the chromosome-22 fixture.
Fresh-process runs did not improve, and an uncached BGEN open cost about 3 ms
more. These results describe that workload and cache state, not a general
speed guarantee.

Native decode buffers submitted to JAX transfer their allocation into NumPy;
there is no full genotype memcpy at the binding boundary. Phenotype,
covariate, and single-use LOCO matrices also transfer their allocations
directly into NumPy. Native input indexes each selected LOCO file once using
byte offsets and line numbers. Files with identical headers share one
loader-side identifier index and one alignment recipe per group; those large
header strings are discarded after source construction. Resume planning
validates only chromosome blocks that still need output. When execution
reaches one of those blocks, input reads, parses, finite-validates, and aligns
just that chromosome into its final trait-major matrix. File metadata snapshots
and raw-row SHA-256 digests reject changes between indexing and deferred
reading. Indexing also computes the exact whole-file SHA-256 used by output
fingerprints, avoiding a second complete read. Output verifies and pins that
indexed source identity; observable identity changes cause an error.
The digest describes the bytes read during indexing. Inputs must remain
unchanged during a run: metadata checks cannot detect every concurrent edit
on a filesystem with coarse timestamps, while deferred row digests protect
the prediction values actually read. Persisted fingerprint values and resume
compatibility are unchanged for unchanged inputs.
Fully committed chromosomes therefore never allocate or parse
prediction values. A repeated noncontiguous chromosome block alone keeps one
matrix for safe clones until its final planned use.

For each complete JAX input shape, dosage and packed8 delivery keep the variant
dimension fixed across chunks. A short chromosome-final chunk is padded only
after exact BGEN decode to `min(bsize, input variant count)`; metadata,
statistics written to output, and result rows retain the logical variant count.
Chunk grids restart at each chromosome, avoiding the extra boundary fragment
created by a whole-file grid. This trades bounded tail transfer and compute for
reuse of that shape's executable. Different aligned sample counts or trait
counts produce different complete JAX shapes and may compile separate
executables.

The native association scheduler starts one compute thread, one host-result
materialization thread, and one bounded channel set for each direct delivery.
At a chromosome boundary, all results drain and the compute worker acknowledges
destruction of the replaced JAX state before its successor is built, avoiding
both per-chromosome worker churn and overlapping chromosome-state device
memory. Group-level device state is created at first use and released after its
final chromosome preparation. Fully resumed phenotype groups initialize
progress but do not select BGEN samples, prepare JAX state, or start scheduler
workers. Eligible GPU groups can also use the bounded source-sharing
strategy below.

Within a run, successive groups reuse the compressed packed8 layout plan when
their ordered pending chunk ranges match exactly. Different sample masks can
share that geometry, while different resume subsets replace the one cached
plan. This plan cache retains only chunk metadata; statistical state remains
specific to each aligned sample group.

### Share a decoded block across different sample masks

For compatible zlib packed8 GPU input, quantitative analyses can share
a decode across two to eight groups with different sample masks. Binary
score requires eight groups with the same pending blocks. Smaller binary
tiles and approximate Firth use sequential group delivery. Traits with
identical masks already belong to one group. For each shared block the
engine decodes all source pairs once. Each consumer selects its own samples, computes its
own moments and receives private results. The engine waits for all consumers
before releasing the source. Writer count, variant order and resume coverage
stay unchanged. A range needed by just one group uses ordinary delivery.

A tile contains at most eight consecutive groups. The engine limits one
shared source to 128 MiB, combined group state to 64 MiB and estimated
private batches to 768 MiB per tile. The source limit allows at most
4,094 source samples with a block width of 16,384. Larger inputs may fit
with smaller blocks. If the next groups cannot share, the first runs
alone. Mixed delivery, unsupported backends and tiles with a fully
completed group or disjoint pending plans use ordinary delivery. These limits cover specific array payloads. Leave room
for temporary buffers, solver workspaces and allocator reservations.

These groups share one block at a time and release it after use. This
reuse requires no cache. For sequential Firth groups you can separately
[retain source blocks](#reuse-source-blocks-across-firth-sample-masks).

### Reuse decoded batches across Python calls

For repeated, sequential calls in one Python process, an optional cache can
keep packed probability pairs and their integer summaries on the GPU. Use
separate output directories for each configuration. The following example
allows up to 4 GiB for retained arrays.

```python
from g import cli
from g.backend import packed8_cache

with packed8_cache.resident_packed8(maximum_bytes=4 * 1024**3) as cache:
    for configuration in ("binary.toml", "quantitative.toml"):
        exit_code = cli.run(["regenie", "--config", configuration])
        if exit_code:
            raise SystemExit(exit_code)
    print(cache.hits, cache.prepared_hits, cache.misses, cache.resident_bytes)
```

Use this internal Python helper within a single execution context. A
separate CLI process starts with an empty cache. Ordinary runs leave the
cache disabled. The first pass pays the upload, decode and retention costs.
Leave it disabled for a single analysis. With an already warm file index
and enough space for all blocks, the [initial cache study](../development/gpu-architecture-review-2026-12-23.md#including-the-first-fill)
found that four analyses took 23–33% less total time than ordinary calls
on the two measured chromosomes, including the first fill. A
[follow-up comparing cache versions](../development/gpu-architecture-review-2026-12-23.md#first-fill-and-repeated-scans)
measured the benefit of overlapping the first fill with computation.
Every analysis still computes the association and writes its own output.
On verified GPU cache hits, quantitative scoring reads the genotype mean
and imputed dosage square sum directly, including on padded tail blocks.
Fresh uploads and both binary modes retain their existing buffer ownership.
The [warm measurements](../development/gpu-architecture-review-2026-12-23.md#repeated-quantitative-scans-and-alternating-inputs)
separate this saving from the benefit of keeping multiple BGEN indexes.
The GPU cache still switches to one active file generation at a time.

By default the cache retains contiguous sample selections through the
ordinary compressed GPU path. The producer reserves space before it
submits the upload and the compute worker fills each entry during
decoding. Indexed selections and the shared source route bypass this
policy. Use an unchanged BGEN throughout each scan.

The `hits` counter includes two cases.

- Before the reader has a reusable index, a hit requires exact equality of
  the metadata and used compressed bytes. It skips the upload and inflation.
- After the reader publishes a verified index, `prepared_hits` counts the
  subset of hits that also skip packing, scheduling and comparing each
  compressed block. An existing entry can move to this path on its first
  exact comparison against that index.

The reader observes the open file for at least two seconds before
publishing a freshly parsed index on a subsequent open. The reader never
sleeps to achieve this. Short sequences of calls, frequent file changes
and indexes above the reader's size limit can stay on the byte comparison
path. A changed file or evicted index cannot use an earlier generation's
prepared blocks. Reuse also requires the same device, contiguous selection,
variant range and block geometry. A new process starts over.

After a successful native call the first repeat can use the checks
Rust performed on every row of a full block. Padded tails and entries
from an unsuccessful or unfinished call still receive a separate check
before reuse. This [first-repeat optimization](../development/gpu-architecture-review-2026-12-23.md#reuse-of-validated-statistics)
requires no additional settings. It applies to the ordinary resident
cache across calls in the same Python process.

A verified full block can also reuse the Arrow columns for variant
metadata, allele frequency, observation count and INFO. A hit skips
the transfer and conversion of the two integer sums and row statuses.
The engine computes the phenotype statistics and Firth decisions again
for every output. The final padded block still follows the regular
statistics path. A block promoted by exact byte comparison can supply
columns after that verified call succeeds.

The budget covers retained device array payloads. Host memory also
holds the immutable Arrow columns and their source metadata until
the entries are released. Leave room for the association
working set, temporary copies, allocator reservations and CUDA workspaces.
On supported GPUs the packed8 decoder uses a [private CUDA memory pool](../development/gpu-architecture-review-2026-12-23.md#private-cuda-workspace-pool)
even when the genotype cache is off. Its release threshold is 192 MiB
per CUDA context. The driver can keep free pages across synchronizations
and larger batches may need more space. Closing the genotype cache
does not close this pool.

A batch needs approximately `variants × (2 × selected_samples + 37)` bytes
including padding. Before promotion, host memory also holds a copy of the
used compressed bytes and metadata. Promotion releases these copies.
When the budget fills, later batches run normally. Leaving the context releases all retained
references, including on an exception. This cache is independent of the
persistent JAX compilation cache. See the
[GPU measurements](../development/gpu-architecture-review-2026-12-23.md#implementation-results)
for the warm workloads, validation and costs of the first pass.

### Reuse source blocks across Firth sample masks

When a single approximate-Firth analysis includes traits with **different
sample masks**, the default engine processes the groups sequentially.
With a warm, verified BGEN index you can keep full probability pairs on
the GPU between groups. This avoids reading and inflating the same block
for each mask. Each group still computes its own statistics and correction
decisions in its original order.

```python
from g import cli
from g.backend import packed8_cache

with packed8_cache.resident_packed8(maximum_bytes=3 * 1024**3) as cache:
    cache.share_firth_sources = True
    exit_code = cli.run(["regenie", "--config", "multiple-firth-traits.toml"])
    if exit_code:
        raise SystemExit(exit_code)
    print(cache.source_fills, cache.source_hits)
```

Set the flag before starting the analysis. Use the default policy for
repeated analyses of the same contiguous sample selection. The flag
affects only approximate Firth. Both policies share the scope's byte
budget. `source_fills` counts full blocks retained and `source_hits`
counts later group selections served from those blocks. These counts are
separate from `hits`, `prepared_hits` and `misses`.

One source block needs `padded_variants × (2 × source_samples + 4)`
bytes. The per-block limit is 128 MiB. With 2,504 samples and 26 blocks
of 16,384 variants, retaining every source takes about 1.99 GiB plus
the working memory for analysis. Unverified inputs and blocks outside
the budget use ordinary delivery. In a fresh Python process the example
can report two zero counters until the reader publishes the BGEN index.
A warm JAX compilation cache alone does not make an index eligible.
See the [warm GPU measurements](../development/gpu-architecture-review-2026-12-23.md#sequential-firth-source-reuse)
for the tested workload and limitations.

### Reuse exact genotypes from host memory

For many GPU analyses of the same complete sample set, you can keep a
two-bit copy of the genotypes in host memory and upload one block at a
time. This leaves GPU space for scoring and Firth correction. If you
already use `resident_packed8`, that policy takes precedence.

Set **`GWAS_ENGINE_HARDCALL_CACHE_DIR`** to an absolute path in a private,
trusted directory before starting your analysis process. For example,
on a machine with a private home directory, run the following in the
shell that launches your Python workflow.

```sh
export GWAS_ENGINE_HARDCALL_CACHE_DIR="$HOME/.cache/g/hardcalls"
mkdir -p -m 700 "$GWAS_ENGINE_HARDCALL_CACHE_DIR"
```

Run the same sequence of `cli.run` calls as usual with separate output
directories, outside the GPU cache context. Leave the variable unset
for ordinary delivery. Relative paths also disable the feature.

- The first eligible scan converts the entire source. A single uncertain
  probability or missing call prevents conversion. The engine never
  rounds probabilities. This path requires zlib Layout 2 packed8,
  unphased diploid calls, the original full sample order, little-endian
  storage and a matrix of at most 2 GiB. Subsets, reordered samples,
  mixed delivery and paired group execution use their existing paths.
- The process can keep up to eight results for verified sources,
  including rejections. Matrices share a **2 GiB** limit in host memory.
  Switching between chromosomes can reuse both matrices while their
  indexes and rows remain cached. The least recently used entries leave
  first. Active transfers keep their rows alive until they finish.
- Reuse requires the same cache directory and a verified index. The
  reader must reopen the source at least two seconds after its first
  observation before it can publish that index. On filesystems
  with whole-second change times, creating a persistent copy also
  requires a later open in the same process.
- Each file uses `40 + 4 × variants × ceil(samples / 16)` bytes. It holds
  **sensitive genotype data**. Files are private to the creating user
  and remain until you remove them. Keep the original BGEN. A new process
  reads and verifies both files, which can cost more than one ordinary
  scan. A damaged file is ignored and the engine can rebuild it. If
  writing fails, the prepared matrix can still be used in memory.

The [original V100 measurements](../development/gpu-architecture-review-2026-12-23.md#two-bit-storage-for-repeated-scans)
suggested about 28–50 scans to recover the cost of preparing a new file,
or 9–16 scans when loading an existing copy. These estimates assume
a verified index and memory-backed local storage. Leave the option off
for one-off analyses. See the [host preparation measurements](../development/gpu-architecture-review-2026-12-23.md#alternating-two-bit-matrices)
for the separate cost of switching between warmed inputs.

## Runtime Knobs

Use the current packaged defaults first. Override only with measurements.

| Option | Main effect |
| --- | --- |
| `--bsize` | Variants per chunk; affects memory, JAX shapes, compilation, and per-chunk overhead. |
| `[compute] device` | JAX execution target, `cpu` or `gpu`. |
| `[compute] mixed_genotype_delivery` | Allow packed8 delivery for compatible GPU blocks in zlib files that also need dosage. |
| `[compute] cpu_threads` | Native Rayon worker count for Rust-owned work. |
| `[compute] multi_phenotype_sample_mode` | Per-phenotype or shared complete-case sample alignment. |
| `[output] writer_threads` | Fix the Parquet writer count or omit it for [automatic sizing](#parquet-output). |
| `[compute] firth_batch_size` | Approximate-Firth candidate batch size. |
| `[compute] firth_candidate_capacity` | Per-trait scaling value for the aggregate hard approximate-Firth capacity; larger values increase the static executable shape. |
| `[compute] jax_cache_dir` | Optional location override for the always-enabled persistent JAX compilation cache. |
| `[diagnostics] telemetry` | `off`, `progress`, or `profile`; profile mode can perturb timing. |

The BGEN reader uses internal 32-variant decode tiles. Linear and binary GPU
runs use packed8 delivery when the entire input passes compatibility checks,
including for multi-phenotype groups. CPU runs and other supported inputs
use dosage delivery by default. Multiallelic, non-diploid, or otherwise
unsupported input fails validation.

For zlib BGEN Layout 2 files, [mixed genotype delivery](configuration.md#mixed-genotype-delivery)
can keep eligible blocks on the packed8 path. A single variant requiring
dosage sends its entire block through the CPU decoder, so the benefit depends
on `--bsize` and how those variants are distributed. Warm up both delivery
paths before measuring throughput.

### Sizing the approximate Firth candidate buffer

The hard limit for a compute group is
`min(firth_candidate_capacity, static chunk width) × trait count`.
All traits in the group share this buffer. For example, two traits with
1,536 and 512 candidates fit the default combined limit of 2,048.
One more candidate in either trait exceeds that limit. The separate 64-carrier limit determines whether
the solver can use a compact representation. The default
`[compute] firth_batch_size` of 512 controls how many candidates the solver
processes together. Increasing it leaves the hard limit unchanged.
Larger solver batches can reduce cache-loading time in fresh processes while
increasing device execution time. Measure the complete workflow when tuning.

For one trait, the defaults allow 1,024 of 16,384 variants per full chunk
(6.25%). With uniformly distributed null p-values and a threshold of 0.10,
the expected count is 1,638.4. Even at 0.05 a local cluster of associations
can exceed capacity. Estimate the peak count per chunk across the group
using a matched score-only run. To accommodate every possible candidate,
set `[trait] bsize` at or below `[compute] firth_candidate_capacity` and
check the memory required on the target device.

There is no automatic overflow retry. After device-to-host synchronization,
the engine reports the actual count and capacity and rejects the entire
overflowing batch. Earlier output parts may exist and the run is incomplete.
Increase `[compute] firth_candidate_capacity` or reduce `[trait] bsize`
and start a fresh run with a new output path. Both settings affect the
execution plan, so the previous run cannot be resumed with those changes.

### Device transfer and cache settings

By default, for compatible zlib-compressed packed8 input, GPU runs transfer aligned raw
DEFLATE members and decode them on the active device with nvCOMP. Selection,
exact integer summaries, and packed probability-pair construction stay on the
device; association kernels consume that representation without first
materializing a host dosage matrix. CPU runs, non-zlib BGEN encodings, and
inputs requiring dosage retain the native host decoder. The nvCOMP library and
private JAX FFI target are initialized lazily only when a compressed packed8
group is prepared, so those fallback paths do not pay its initialization cost.

For ordinary compressed packed8 runs with approximate Firth, the scheduler
can [check the next upload](../development/gpu-architecture-review-2026-12-23.md#overlapping-upload-checks-with-firth-computation)
while the GPU processes the previous block. This happens automatically
outside the resident cache. On Linux with one local
CUDA device, Rust transfers compressed bytes on a separate stream and
passes the completed buffer to JAX. Up to four buffers per backend can
each hold one compressed block in pinned host memory and one copy on the
GPU. These buffers are separate from the decoder workspace. If no slot
or staging memory is available, the engine uses the usual JAX transfer.
See the [warm GPU measurements](../development/gpu-architecture-review-2026-12-23.md#native-firth-uploads)
for the two chromosome sizes tested.

If the resident GPU cache has too little room for a verified Firth
block, the same transfer path can handle that block. This preserves
already retained blocks for the next scan. Pending reservations, possible
byte comparisons and shared-source caching keep their existing behavior.
See the [partial cache measurements](../development/gpu-architecture-review-2026-12-23.md#firth-transfers-with-a-partial-cache)
for the effect at different budgets.

Current default values are in `crates/interface/src/config.default.toml`.
Older pre-release configurations may contain
`firth_newton_raphson_zero_start_iterations`. Remove that key when upgrading;
the production scalar solver always starts at zero and the separate setting was
unreachable, so it is no longer accepted.

Project profiling recipes isolate CPU JAX caches by host and CPU feature
fingerprint under `/tmp/g-jax-cpu-profile-cache` by default. This avoids reusing
CPU AOT artifacts across SLURM nodes when profile outputs are stored on shared
filesystems. GPU profile caches remain node-local under `/tmp/g-jax-profile-cache`
or `/tmp/g-jax-binary-hot-cache` unless `G_PROFILE_GPU_JAX_CACHE_PARENT` is
overridden.

## CPU Runs

CPU runs exercise native BGEN decode, sample alignment, output writing, and JAX
CPU kernels. For large scans on a cluster, submit to a compute node instead of a
login node and set `[compute].cpu_threads` to the scheduler CPU count.

```bash
uv run --no-sync g regenie \
  --qt \
  --bgen /path/to/genotypes.bgen \
  --sample /path/to/genotypes.sample \
  --phenoFile /path/to/phenotypes.tsv \
  --phenoCol phenotype_continuous \
  --pred /path/to/regenie_step1_qt_pred.list \
  --out /path/to/output/g_cpu_regenie2
```

## GPU Runs

GPU runs require a CUDA-capable JAX environment and a GPU allocation. Single
phenotype scans can still be limited by BGEN decode, transfer, and output rather
than accelerator compute.

Useful GPU checks:

```bash
uv run python -c "import jax; print(jax.devices())"
uv run --no-sync g regenie --config gpu.toml ...
```

Multi-phenotype quantitative runs can amortize BGEN decode and process startup
when sample semantics allow it. Use `per-phenotype` for separate-run semantics
and `complete-case` only when the shared complete-case intersection is intended.

As a practical rule of thumb:

- `per-phenotype` maximizes per-trait usable samples and is the conservative
  choice when missingness differs by phenotype.
- `complete-case` tends to reduce repeated alignment work because one shared mask
  is used across traits, but it can reduce sample size for each trait and change
  statistics when missingness differs.

If speed is the only concern, test both modes on a small representative subset
before changing production scripts.

## Parquet Output

Each phenotype run writes a `parts/` Parquet dataset. `writer_threads` is the
public filesystem-throughput control. Queue depth, part grouping, and
compression are internal output policies.

Omit `writer_threads` to use the four-worker default with automatic
expansion to six for a large repeated GPU scan. Expansion requires all
of the following conditions.

- A single quantitative or binary score phenotype without Firth.
- A verified packed8 index and confirmed resident coverage of the same
  contiguous sample selection and planned blocks.
- At least 12 Parquet files and at least eight available CPU threads.
  An explicit `cpu_threads` setting below eight disables expansion.
- A fresh output run. Resume keeps the configured count.

An explicit `writer_threads` value, including `4`, fixes the pool size.
The manifest records the actual count in `runtime.writer_threads`.
The execution plan and effective TOML retain the base count, keeping
the resume hash stable when cache coverage changes. Running the saved
TOML directly fixes that count. Remove its `writer_threads` line to
enable automatic sizing again. See the [paired measurements](../development/gpu-architecture-review-2026-12-23.md#parquet-writers-and-resident-arrow-columns)
for the tested workloads.

For a single phenotype, a worker starts encoding each file when its first
chunk arrives. Closing one file can overlap encoding the next. For multiple
phenotypes the shared pool receives complete batches so an unfinished file
cannot block delivery to other phenotypes. Both paths publish completed
files atomically, with the same chunk boundaries and footer metadata.
Storage latency still affects setup, file completion and the terminal manifest.

## Measuring

Production mode:

```toml
[diagnostics]
telemetry = "progress"
```

Profile mode:

```toml
[diagnostics]
telemetry = "profile"
```

Development benchmark protocols and repository-specific SLURM recipes live in
[Benchmarking](../development/benchmarking.md) and
[Server Gauss SLURM](../development/server-gauss-slurm.md).
See the [warm GPU experiments](../development/performance-review-2026-12-21.md)
for workload details, timings and limits on interpreting them.

## CPU cost of posterior INFO

With `--minINFO` the CPU decoder computes posterior INFO from the same
probability block it uses for dosages. Each aligned sample group decodes
each pending variant once. Traits in that group share the result.
Only the two binary64 scores per logical variant travel with the batch
to the writer. No genotype probabilities are retained for output.

The writer applies the cutoff after association testing. Scans still
compute scores and any Firth corrections for the full input. A smaller
output therefore does not guarantee a faster scan. Without a cutoff G
skips posterior calculations. When comparing warm runs, keep the sample
groups, input blocks, filter scope and threshold fixed. Report both input
and retained counts.
