# Deep review of `kirilledition/g`

**Review date:** 2026-07-31  
**Reviewed revision:** [`823c9f075bbdd9b3bcdbaf5680678970996ee15d`](https://github.com/kirilledition/g/commit/823c9f075bbdd9b3bcdbaf5680678970996ee15d)  
**Primary goal:** replace REGENIE Step 2 in existing UK Biobank and All of Us GWAS pipelines, with wall-clock throughput as the dominant engineering objective  
**Review type:** static code, architecture, statistical-contract, and committed-performance-evidence review

## Executive verdict

`g` has unusually good foundations for an early HPC/scientific system: Rust owns orchestration and I/O, Python/JAX is behind a coarse batch boundary, CUDA is being introduced selectively, queues are bounded, sample alignment is explicit, and the repository preserves both numerical and performance evidence.

It is **not yet safe to present as a drop-in REGENIE Step 2 replacement**. The decisive problems are not the Rust/JAX split:

1. There are confirmed statistical-contract divergences that can change the row set or values relative to REGENIE.
2. The default GPU geometry is not viable at UK Biobank sample counts, especially for approximate Firth.
3. The parity evidence is small-cohort, incomplete, and tied to an older commit.
4. The CLI, defaults, allele/case coding, filenames, and output schema do not match existing REGENIE pipelines.
5. Full All of Us short-read WGS is distributed as Hail VDS, while `g` is currently a biallelic BGEN engine.

The recommended direction is to **retain the current Rust orchestration plus coarse backend boundary**, repair and qualify the scientific contract first, add an isolated REGENIE-compatibility frontend/output sink, and then attack the UKB-scale throughput bottlenecks in the order shown below.

| Area | Current verdict |
|---|---|
| Core architecture | Keep; refine lifecycle and plan types |
| REGENIE numerical/row-set parity | Blocked by confirmed divergences |
| Existing-pipeline replacement | Blocked by CLI/default/output incompatibility |
| UKB autosomal score tests | Promising, but not target-scale qualified |
| UKB approximate Firth | Default batch geometry is infeasible |
| Sex chromosomes | Not REGENIE-compatible |
| All of Us full srWGS | Native input path absent |
| Performance claim | Hot-path evidence is promising; fresh-process and UKB-scale evidence is insufficient |

## Scope, method, and limitations

The review traced:

- the Python and Rust CLI/configuration surface;
- plan construction, preflight, scheduling, bounded queues, and output;
- BGEN indexing, host decode, packed delivery, nvCOMP, and JAX device transfer;
- linear, binary score, null logistic, approximate-Firth, and raw-CUDA paths;
- checked-in REGENIE reference behavior and parity tests;
- committed profiling notes and rejected optimization experiments;
- operational reproducibility, resume identity, and concurrent-output safety.

The environment did not contain `cargo`, a target GPU, the UKB/AoU inputs, or the repository's ignored benchmark artifacts. I therefore did not compile the Rust/CUDA code or rerun the parity/performance suites. Findings are marked as:

- **Confirmed:** directly follows from current code or checked-in configuration.
- **High-risk divergence:** current behavior materially differs from REGENIE, but target data are needed to quantify frequency and effect.
- **Hypothesis:** plausible optimization that requires target-scale profiling.

No repository files or GitHub state were modified.

## Execution architecture

```mermaid
flowchart TD
    A["Python/Rust CLI"] --> B["Typed request and run plan"]
    B --> C["Rust coordinator"]
    C --> D["BGEN, samples, LOCO inputs"]
    D --> E["Delivery and bounded queues"]
    E --> F["PyO3 batch backend"]
    F --> G["JAX score/null kernels"]
    F --> H["Raw CUDA Firth / nvCOMP"]
    G --> I["Rust materialization"]
    H --> I
    I --> J["Parquet parts and manifest"]
```

This is a sensible ownership boundary. The main architectural problem is not “Python in an HPC app”; it is that capability resolution, memory planning, scientific compatibility, and run identity are not yet first-class enough.

## What is already strong

1. **Coarse language boundary.** Rust does not call Python for every variant. The backend contract operates at group/chromosome/batch granularity, which is the right shape for retaining JAX while incrementally adding CUDA.

2. **Clear host ownership.** Rust owns input discovery, scheduling, output, resume, and most data-lifecycle decisions. This makes a future pure-CUDA score path possible without duplicating the whole product.

3. **Bounded concurrency.** The compute/materialization pipeline has bounded transfer and result queues rather than unbounded buffering. This is an important property once chunks become multi-gigabyte.

4. **Careful alignment and fingerprints.** Sample alignment and source identity receive more attention than is typical in early scientific systems.

5. **Performance discipline.** The repository records negative experiments, target hashes, GPU traces, application gates, and code-size/HLO constraints. For example, the current profiling notes explicitly show that immediate auxiliary-stream overlap and deeper lookahead did not help the 1KG workload rather than assuming they would.

6. **Selective CUDA migration.** The raw-CUDA Firth module is context-cached, lazy, and uses the XLA stream. That lifecycle looks substantially sound. Moving only measured kernels is a better strategy than rewriting the full JAX backend preemptively.

7. **Pinned compute environment.** JAX/JAXlib and native kernel artifacts are tightly pinned. The missing piece is recording the *resolved* backend and build identity in output/resume metadata.

## P0: blockers before a replacement claim

### P0.1 — Covariate rank handling can reject normal large-cohort designs

**Status: Confirmed**

The native preflight computes an SVD but derives its cutoff using `f32::EPSILON`:

- [`crates/engine/src/preflight.rs:139-152`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/engine/src/preflight.rs#L139-L152)

At approximately 500,000 samples, the resulting relative cutoff is about 0.06, so a matrix with condition number only around 17 may be declared rank-deficient. An intercept plus age, sex, and naturally scaled PCs can easily exceed that. The actual models then use raw float32 covariates and normal-equation-style factorization:

- [`regenie2_linear/state.py:49-80`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_linear/state.py#L49-L80)
- [`regenie2_binary/state.py:121-180`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/state.py#L121-L180)

The checked-in REGENIE reference constructs a double-precision orthonormal basis:

- [`reference/regenie-patched/src/Pheno.cpp:1107-1115`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/reference/regenie-patched/src/Pheno.cpp#L1107-L1115)
- [`reference/regenie-patched/src/Pheno.cpp:1660-1680`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/reference/regenie-patched/src/Pheno.cpp#L1660-L1680)

**Required change**

- Perform rank revelation and orthonormalization in f64 on the host.
- Define a versioned policy for exact/near collinearity.
- Pass a stable orthonormal basis to device code.
- Test both raw and standardized UKB-style covariates at N=50K, 500K, and 1M.

This is simultaneously a correctness repair and a numerical-performance improvement: a small, well-conditioned basis makes downstream solves more stable and predictable.

### P0.2 — Null approximate-Firth failure is propagated incorrectly

**Status: Confirmed**

REGENIE tries its null-model fallback and, if the phenotype's null Firth still fails, suppresses all tests for that phenotype:

- [`Step2_Models.cpp:1005-1155`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/reference/regenie-patched/src/Step2_Models.cpp#L1005-L1155)

`g` records a NaN null likelihood but preserves score-test state:

- [`firth/null.py:298-420`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/firth/null.py#L298-L420)
- [`regenie2_binary/state.py:245-283`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/state.py#L245-L283)

The failure is then applied only to variants chosen as Firth candidates:

- [`firth/batch/prepare.py:155-173`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/firth/batch/prepare.py#L155-L173)

With `pThresh < 1`, non-candidate score rows can remain valid where REGENIE skips the entire phenotype. The current test forces all rows to be candidates, so it cannot observe this:

- [`tests/test_regenie2_binary_pipeline.py:1009-1037`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/tests/test_regenie2_binary_pipeline.py#L1009-L1037)

**Required change**

- Implement the same pseudo-null fallback contract as the supported REGENIE version.
- Carry an explicit chromosome/phenotype validity state.
- Suppress every row for a failed null, independent of candidate selection.
- Add tests for partial and total null failure with `pThresh` below one.

### P0.3 — Binary null fitting diverges under severe imbalance

**Status: High-risk divergence**

`g` currently uses zero initialization, f32 arithmetic, probability clipping at `1e-6`, weight flooring at `1e-8`, and a fixed ridge:

- [`null_logistic.py:34-79`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/null_logistic.py#L34-L79)
- [`regenie2_binary/state.py:139-180`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/state.py#L139-L180)
- [`config.default.toml:18-23`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/interface/src/config.default.toml#L18-L23)

The checked-in REGENIE path uses double-precision QR, deviance step-halving, an adjusted-score plus relative-deviance convergence rule, and a no-LOCO initialization fallback:

- [`Step1_Models.cpp:54-222`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/reference/regenie-patched/src/Step1_Models.cpp#L54-L222)
- [`Step1_Models.cpp:1760-1806`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/reference/regenie-patched/src/Step1_Models.cpp#L1760-L1806)

A `1e-6` clip caps logits near ±13.8, whereas REGENIE permits a much wider range. For rare diseases, quasi-separation, or extreme LOCO offsets, this can change the score statistic, Firth candidate set, and convergence outcome.

**Required change**

- Make a high-precision null fit the scientific reference path.
- Match initialization, convergence, step-halving, and fallback behavior before optimizing.
- If a faster mixed-precision path is retained, gate it behind an explicit compatibility policy and qualify it by prevalence/MAC/p-value stratum.

### P0.4 — Default filtering and reported INFO do not match REGENIE

**Status: Confirmed**

REGENIE's default Step 2 minimum MAC is five. `g` exposes no equivalent filter and may report MAC 1–4 variants:

- [`crates/interface/src/cli/parser.rs:57-93`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/interface/src/cli/parser.rs#L57-L93)
- [`regenie2_binary/score.py:149-211`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/score.py#L149-L211)
- [`regenie2_linear/score.py:90-141`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_linear/score.py#L90-L141)

The output schema also omits MAC:

- [`crates/output/src/schema.rs:12-29`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/output/src/schema.rs#L12-L29)

The current INFO calculation is dosage-sample variance divided by `2p(1-p)`:

- [`crates/genotype/src/preprocess.rs:232-247`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/genotype/src/preprocess.rs#L232-L247)

REGENIE's BGEN INFO calculation uses one minus posterior genotype variance divided by HWE variance:

- [`reference/Geno.cpp:2034-2064`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/reference/regenie-patched/src/Geno.cpp#L2034-L2064)
- [`reference/Geno.cpp:3150-3181`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/reference/regenie-patched/src/Geno.cpp#L3150-L3181)

The parity suite does not compare INFO. Low-variance filtering also differs: `g` uses a much larger relative/absolute floor than REGENIE's binary-score threshold.

**Required change**

- Implement phenotype/sample-subset-specific, sex-aware MAC.
- Match REGENIE defaults unless the compatibility frontend explicitly overrides them.
- Compute and emit REGENIE-compatible INFO from posterior probabilities.
- Emit MAC, case/control counts where applicable, correction method, and failure state.
- Require exact row-set/filter parity before accepting numeric tolerance results.

The public REGENIE option reference documents the default `--minMAC 5`, Step 2 flags, and output conventions: [REGENIE options](https://rgcgithub.github.io/regenie/options/).

### P0.5 — Sex chromosomes and multiallelic records are not compatible

**Status: Confirmed**

The BGEN decoder rejects non-diploid ploidy:

- [`variant_major.rs:99-117`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/genotype/src/bgen/decode/variant_major.rs#L99-L117)
- [`probability.rs:146-161`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/genotype/src/bgen/decode/probability.rs#L146-L161)

Allele frequency assumes a `2N` denominator, and LOCO chromosome normalization does not equate `X`, `chrX`, and chromosome 23:

- [`preprocess.rs:232-247`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/genotype/src/preprocess.rs#L232-L247)
- [`crates/input/src/regenie/mod.rs:19-28`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/input/src/regenie/mod.rs#L19-L28)

The indexer aborts on multiallelic BGEN records:

- [`crates/genotype/src/bgen/index.rs:128-160`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/genotype/src/bgen/index.rs#L128-L160)

REGENIE contains explicit male, non-PAR, and chromosome-23 handling. Existing UKB/AoU pipeline replacement therefore requires one of:

- full ploidy/sex/PAR support in the canonical genotype contract; or
- an intentionally autosomes-only product claim enforced at the CLI, with exact preprocessing requirements.

For All of Us, a biallelic normalization/decomposition contract must be explicit and tested rather than implicit.

### P0.6 — UKB-scale default memory geometry is infeasible

**Status: Confirmed**

The default batch size is 16,384 variants:

- [`config.default.toml:1-4`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/interface/src/config.default.toml#L1-L4)

Chunk construction uses the configured fixed size, while preflight checks counts and integer ranges but not available GPU memory:

- [`crates/engine/src/run.rs:124-139`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/engine/src/run.rs#L124-L139)
- [`crates/engine/src/preflight.rs:80-111`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/engine/src/preflight.rs#L80-L111)

For N=488,315, the irreducible matrix geometry is:

| Variants/chunk | Packed8 probability pair | Packed + one f32 dosage | Packed + two f32 dosages |
|---:|---:|---:|---:|
| 2,048 | 1.86 GiB | 5.59 GiB | 9.31 GiB |
| 4,096 | 3.73 GiB | 11.18 GiB | 18.63 GiB |
| 8,192 | 7.45 GiB | 22.35 GiB | 37.26 GiB |
| 16,384 | 14.90 GiB | 44.71 GiB | 74.51 GiB |

These figures exclude solver state, phenotype/covariate tensors, Firth candidates, XLA arena/workspaces, output buffers, in-flight queue ownership, nvCOMP metadata/temp storage, and the raw uncompressed Layout2 slab. The packed binary path retains a full dosage matrix:

- [`regenie2_binary/api.py:20-46`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/api.py#L20-L46)
- [`regenie2_binary/score.py:256-278`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/score.py#L256-L278)

JAX normally preallocates 75% of GPU memory on first operation unless configured otherwise: [JAX GPU memory allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html). A 16,384-variant default therefore cannot be treated as a production default for 32/40 GB GPUs and is unsafe for Firth even on 80 GB.

Memory is not the optimization objective, but it is a hard throughput constraint: an infeasible batch does not run, and a nearly full device leaves no workspace for efficient kernels.

**Required change: joint memory-aware planning**

Resolve both `variant_chunk_size` and `trait_tile_size` after probing:

- usable/free device memory;
- sample count and selected-sample density;
- analysis mode;
- packed/decoded delivery path;
- number of traits in the tile;
- Firth batch/candidate capacity;
- compressed-decode workspace;
- XLA compiled temporary memory;
- queue/in-flight buffer count;
- a versioned safety margin.

Use a small set of stable buckets, such as 2K/4K/8K/16K variants, to control compilation cardinality. An explicit size must fail before output mutation with a byte-by-byte estimate.

### P0.7 — Current HEAD is not scientifically qualified by the checked-in parity evidence

**Status: Confirmed**

The full golden corpus is 1KG chromosome 22 with N=2,504, one quantitative phenotype, and one synthetic binary phenotype:

- [`documentation/development/regenie-parity-suite.md:45-103`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/documentation/development/regenie-parity-suite.md#L45-L103)

It does not cover UKB/AoU-scale reductions, severe imbalance, separation, MAC strata around the default filter, missingness patterns, sex chromosomes, multiallelic inputs, default allele orientation, or default 0/1 case coding. The comparator does not check MAC, INFO, case/control counts, or exact per-row failure/correction identity:

- [`tests/test_regenie2_parity.py:290-357`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/tests/test_regenie2_parity.py#L290-L357)

The checked-in qualification metadata names commit `68f831…`, not reviewed HEAD `823c9f…`:

- [`tests/parity/golden_metadata.json:132-162`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/tests/parity/golden_metadata.json#L132-L162)
- [`tests/parity/golden_metadata.json:236-262`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/tests/parity/golden_metadata.json#L236-L262)

Neither regular PR CI nor the monthly science workflow runs the full parity phases:

- [`.github/workflows/pr-ci.yml:193-201`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/.github/workflows/pr-ci.yml#L193-L201)
- [`.github/workflows/science-monthly.yml:64-72`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/.github/workflows/science-monthly.yml#L64-L72)

This does not prove current HEAD fails the existing golden. It means the repository does not contain evidence that the release commit passes it.

**Required change**

- A release is qualified only when oracle inputs, REGENIE version, GPU/backend, configuration, and exact `g` source SHA are recorded.
- Any math, decoder, native kernel, filtering, or output-contract change invalidates the qualification.
- PR CI should keep small end-to-end science smoke cases.
- A self-hosted required check should attach the full exact-SHA parity report before a release tag.

### P0.8 — The product surface is not a drop-in REGENIE Step 2 interface

**Status: Confirmed**

Common REGENIE pipelines expect flags such as `--step 2`, `--bgen`, `--pred`, `--phenoFile`, `--covarFile`, `--bt`, `--firth --approx`, `--ref-first`, lists/filters, and `<out>_<phenotype>.regenie` plus logs. The current CLI exposes a smaller custom surface:

- [`crates/interface/src/cli/parser.rs:29-93`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/interface/src/cli/parser.rs#L29-L93)

The command is `g regenie`, not `regenie`; output is Parquet directories, not REGENIE text/log files:

- [`documentation/public/output-files.md:12-37`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/documentation/public/output-files.md#L12-L37)

Additional semantic incompatibilities:

| Contract | REGENIE default/common behavior | Current `g` behavior |
|---|---|---|
| Counted allele | Default orientation, optional `--ref-first` | Always equivalent to `--ref-first` |
| Binary phenotype | 0/1 default; `--cc12` selects 1/2 | Accepts 1/2 behavior only |
| MAC | Default minimum 5 | No equivalent filter |
| Output | Per-phenotype `.regenie` text and log | Partitioned Parquet/manifest |
| Schema | Includes `TEST`, `EXTRA`, established columns | Different 14-column schema |
| Numeric output | Text precision controlled by REGENIE | Several output fields are Float32 |
| X/ploidy | Explicit supported behavior | Diploid-only decoder |

Official UKB recommendations show the expected Step 2 invocation and chromosome parallelization pattern: [REGENIE recommendations](https://rgcgithub.github.io/regenie/recommendations/).

**Required architecture**

Create an isolated `regenie-compat` frontend:

1. Parse the supported REGENIE Step 2 option vocabulary and reject unsupported options explicitly.
2. Translate into one canonical, typed internal analysis plan.
3. Add a REGENIE-compatible text/log sink alongside the Parquet sink.
4. Run unmodified real pipeline commands as golden integration tests.
5. Keep compatibility quirks out of the math and scheduler.

Do not fork a second compute engine to obtain compatibility.

## P1: highest-value throughput work

### P1.1 — Score packed rows first; decode only actual Firth candidates

**Status: Confirmed structural opportunity**

Firth capacity is fixed at `min(capacity, variants) × trait_count`, with defaults of 1,024 candidates and batches of 512:

- [`variant_major_correction/dispatch.py:35-51`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/variant_major_correction/dispatch.py#L35-L51)
- [`config.default.toml:10-17`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/interface/src/config.default.toml#L10-L17)

Candidate preparation gathers, flips, creates masks, and residualizes fixed-capacity lane×N tensors before inactive batches are guarded:

- [`firth/batch/prepare.py:55-80`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/firth/batch/prepare.py#L55-L80)
- [`firth/batch/prepare.py:124-154`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/firth/batch/prepare.py#L124-L154)
- [`firth/batch/compute.py:303-348`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/firth/batch/compute.py#L303-L348)

At N≈488K, one 1,024×N f32 tensor is about 1.86 GiB; multiplied by eight traits, a single logical tensor becomes about 14.9 GiB. Sparse Firth still creates full-N masks and residualized rows before compaction.

**Target design**

- Compute score tests directly from packed genotypes.
- Compact exact candidate row IDs per trait.
- Gather/decode only candidate rows.
- Put flip, mask, and residualization inside the guarded 512-lane scan.
- For sparse Firth, emit carrier IDs/dosages directly from packed data instead of creating dense full-N masks.
- Keep shapes bucketed, but make the active work proportional to actual candidates.

This is the most important compute/dataflow change because it attacks both infeasible storage and wasted work.

### P1.2 — Redesign the raw-CUDA Firth interface

**Status: Confirmed duplication; gain requires profiling**

The kernel uses one 256-thread block per lane and scans all samples in f64:

- [`firth_components_kernel.cu:1-102`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/compute-cuda/native/firth_components_kernel.cu#L1-L102)

The FFI expects lane×sample phenotype, offset, genotype, and active-mask arrays:

- [`firth_components_ffi.cc:273-351`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/compute-cuda/native/firth_components_ffi.cc#L273-L351)

Python broadcasts all operands:

- [`cuda_components.py:13-50`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/compute/regenie2_binary/firth/cuda_components.py#L13-L50)

An FFI v2 should accept:

- phenotype/offset as trait-major `[T, N]`;
- lane-to-trait IDs;
- candidate genotype rows;
- no all-ones active mask in a dense specialization;
- compact carrier data for sparse specialization.

The kernel also computes log/deviance components on every evaluation. Pseudo-Firth primarily needs them at the terminal LRT, so a score/info/adjustment-only inner loop plus one final deviance evaluation is worth prototyping. Preserve the existing path as the oracle until exact correction-state and numerical gates pass.

### P1.3 — Add trait tiling before attempting unlimited multi-trait fanout

**Status: Confirmed repeated work; exact redesign requires measurement**

Traits are grouped efficiently when sample-index vectors are exactly identical:

- [`crates/input/src/sample/alignment.rs:24-74`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/input/src/sample/alignment.rs#L24-L74)

Distinct phenotype missingness masks cause another group-level genotype pass:

- [`crates/engine/src/run.rs:191-258`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/engine/src/run.rs#L191-L258)

Arbitrarily large groups also expand XLA static shapes and Firth capacity, while partial resume still computes a whole group.

**First change**

- Add deterministic, mode-aware trait tiles.
- Resolve tile size jointly with variant chunk size.
- Preserve identical-mask grouping within tiles.
- Make resume identity and output parts stable across tiles.

**Then measure two reuse designs**

1. A bounded chunk-major compressed/raw-slab cache shared across groups.
2. Retaining a packed device chunk and applying group-specific selection/masks.

The second design can eliminate decompression, but a 16,384×488K packed chunk is already ~14.9 GiB and group-specific allele frequency/INFO/N semantics must remain exact. Do not invert the entire engine to genotype-first without a cost model and traces.

### P1.4 — Amortize process startup for real pipeline usage

**Status: Confirmed lifecycle issue**

The repository's own performance guidance measured a large fresh-versus-hot GPU gap and recommends batching/repeated calls:

- [`documentation/development/performance-discovery.md:85-99`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/documentation/development/performance-discovery.md#L85-L99)

Existing REGENIE pipelines often launch a fresh process per chromosome/phenotype job. A hot same-process comparison therefore does not predict drop-in wall time.

**Recommended product path**

- Add a manifest/batch mode that executes many chromosome/phenotype jobs in one initialized process.
- Consider a local resident worker controlled by a small Rust CLI client.
- Reuse JAX backend initialization, compiled executables, native modules, input indices, and validated capabilities.
- Continue emitting independent, restartable output parts.

If a fresh process must beat REGENIE, treat that as a separate benchmark boundary. A pure Rust/raw-CUDA score-only backend or AOT/PJRT executable may then be justified, but only behind the existing backend interface.

### P1.5 — Remove redundant cold-file work

**Status: Confirmed**

Every open builds a full sequential in-memory BGEN index:

- [`crates/genotype/src/bgen/reader.rs:45-109`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/genotype/src/bgen/reader.rs#L45-L109)
- [`crates/genotype/src/bgen/index.rs:101-240`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/genotype/src/bgen/index.rs#L101-L240)

A fresh packed8 compatibility pass CPU-decompresses every variant before the GPU run decompresses the file again; later runs use a marker:

- [`reader.rs:160-223`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/genotype/src/bgen/reader.rs#L160-L223)

**Recommended change**

- Consume `.bgi` where trustworthy or create a versioned native sidecar containing offsets, alleles, compression/layout facts, and content-bound identity.
- Key compatibility proof by content, size, and relevant header/variant facts rather than path/inode/mtime alone.
- Add an explicit `strict` mode that validates ahead of execution.
- Consider an `optimistic` mode that lets the existing GPU finalizer validate records during the first pass, with an all-or-nothing output/abort contract.

### P1.6 — Support zstd on device when target files require it

**Status: Confirmed fallback; priority depends on actual inputs**

The raw packed GPU path handles zlib/DEFLATE. Zstandard blocks stay on the host path:

- [`documentation/public/input-files.md:60-72`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/documentation/public/input-files.md#L60-L72)

Some UKB-derived BGEN distributions use zstd. NVIDIA nvCOMP supports batched zstd: [nvCOMP low-level supported codecs](https://docs.nvidia.com/cuda/nvcomp/samples/lowlevel_c_quickstart.html).

Implement a zstd path only after inventorying the exact UKB files users will run. Reuse the current capability-proof and finalization design; do not create a second unrelated decoder lifecycle.

### P1.7 — Add simple multi-GPU execution after single-GPU geometry is stable

**Status: Confirmed absence**

There is no mesh/pmap/pjit sharding or multi-device scheduler. The first useful design is not an in-process distributed tensor program:

- run one worker process per GPU;
- shard deterministic variant ranges or chromosomes;
- share immutable input/index sidecars;
- write independent output parts;
- merge/validate manifests transactionally.

This fits GWAS's embarrassingly parallel variant dimension and isolates CUDA/JAX contexts. Only add in-process multi-GPU after measurement shows process-level sharding leaves throughput on the table.

## P1: architecture and operational safety

### P1.8 — Resolve capabilities before creating output

Backend initialization currently precedes native input/resume/capability preflight, while nvCOMP capability is resolved later. The lifecycle should be:

1. Parse and normalize the request.
2. Open/validate inputs and determine sample/variant dimensions.
3. Probe device, JAX, CUDA, nvCOMP, codec, and kernel capabilities.
4. Resolve one immutable execution plan, including chunk/trait buckets.
5. Acquire an output lease and write the initial manifest.
6. Execute.

This avoids expensive initialization before deterministic input failure and prevents outputs from being associated with a backend that was not actually used.

Evidence:

- [`crates/runner/src/run.rs:268-319`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/runner/src/run.rs#L268-L319)
- [`crates/engine/src/run_coordinator.rs:191-243`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/engine/src/run_coordinator.rs#L191-L243)
- [`src/binding/engine.rs:400-430`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/binding/engine.rs#L400-L430)

### P1.9 — Make the analysis plan mode-specific

The current `RunPlan` carries linear, binary-null, and Firth settings simultaneously, so irrelevant settings can leak into validation and resume identity:

- [`crates/plan/src/request.rs:11-95`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/plan/src/request.rs#L11-L95)

Use a tagged structure such as:

```text
AnalysisPlan::Linear
AnalysisPlan::BinaryScore
AnalysisPlan::BinaryApproxFirth
```

Each variant should contain only relevant policies and a versioned scientific-compatibility level. The resolved execution plan should separately record backend, codec, device, shapes, and fallbacks.

### P1.10 — Resume identity is missing the actual build/backend

The manifest hashes inputs and settings but not all of:

- application source/build identity;
- native library and embedded PTX hashes;
- JAX/jaxlib versions;
- selected score/Firth/decode backend;
- fallback reason;
- GPU model/compute capability;
- resolved chunk and trait buckets.

Evidence:

- [`crates/output/src/manifest/header.rs:35-147`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/output/src/manifest/header.rs#L35-L147)

A resumed directory can therefore combine outputs produced by different binaries or kernel paths while appearing compatible. Add a scientific-run fingerprint and fail closed unless the user explicitly starts a new output generation.

### P1.11 — Add an interprocess output lease and durable commit

Output mutation is protected by a process-local mutex; temp names are deterministic:

- [`crates/output/src/manifest/run.rs:297-337`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/output/src/manifest/run.rs#L297-L337)
- [`crates/output/src/writer/job.rs:14-52`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/output/src/writer/job.rs#L14-L52)

Two SLURM jobs targeting the same directory can race. Acquire a durable exclusive lease before any mutation, include job/run identity, and support an explicit stale-lease recovery procedure. After atomic rename, fsync the parent directory. Also close the enqueue-versus-session-close race in the writer pool.

### P1.12 — Telemetry is not yet sufficient for performance decisions

Current progress data cannot reliably separate:

- file read/index;
- host decompression/selection/packing;
- H2D;
- nvCOMP inflate/finalization;
- JAX/raw-CUDA launch;
- synchronization;
- D2H;
- materialization/output;
- queue blocked/full/empty time;
- actual backend/fallback.

Evidence:

- [`crates/engine/src/progress.rs:151-188`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/engine/src/progress.rs#L151-L188)
- [`documentation/development/telemetry.md:113-124`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/documentation/development/telemetry.md#L113-L124)

Add low-overhead aggregate counters plus optional sampled timelines. Every benchmark should state the resolved backend, codec, device, N, V, traits, chunk/tile buckets, candidate distribution, and fresh/hot lifecycle.

### P1.13 — Avoid unsafe external-file mmap assumptions

`BgenReaderCore` maps an externally mutable file. Identity checks do not prevent another process from truncating or overwriting it, which can turn later mapped access into a process fault. For production clusters:

- define and enforce an immutable-input contract; or
- prefer reader-owned positioned I/O/windows for untrusted or mutable inputs.

This is not the throughput lead, but an unexplained SIGBUS in a multi-hour cohort run is operationally unacceptable.

## P2: optimizations to test only after P0/P1

### Fused packed score reduction

Packed binary scoring currently creates a full f32 matrix. The checked-in 256-sample tiled implementation was slower at N=2,504:

- [`documentation/scratchpad/performance.md:1649-1685`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/documentation/scratchpad/performance.md#L1649-L1685)

That negative result should not be extrapolated to N≈488K, where full materialization is infeasible. Sweep 2K–16K sample tiles or implement a fused packed-decode/score reduction that accumulates sufficient statistics without writing V×N f32 dosage.

### Compressed-slab shape buckets

Raw compressed slabs have a fixed maximum shape and padded tail, and the whole slab is device-put:

- [`crates/genotype/src/bgen/raw_deflate.rs:61-75`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/genotype/src/bgen/raw_deflate.rs#L61-L75)
- [`raw_deflate.rs:194-299`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/crates/genotype/src/bgen/raw_deflate.rs#L194-L299)
- [`src/g/jax_backend.py:218-247`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/src/g/jax_backend.py#L218-L247)

Record actual compressed bytes versus transferred bytes. If padding is material at UKB scale, use a small number of shape buckets.

### Pinned staging, streams, and deeper lookahead

These are hypotheses, not current recommendations. The existing 1KG Nsight trace found:

- about 142.3 ms in nvCOMP inflate;
- about 13.8 ms H2D;
- about 11.8 ms packed finalization;
- little immediate overlap window;
- a deeper queue/lookahead experiment that regressed.

Evidence:

- [`documentation/scratchpad/performance.md:1194-1217`](https://github.com/kirilledition/g/blob/823c9f075bbdd9b3bcdbaf5680678970996ee15d/documentation/scratchpad/performance.md#L1194-L1217)

Revisit only after target-scale stage telemetry shows exposed transfer/decode time.

### Output tuning

Current Zstd level 1, batching, and writer choices have measurement support. Do not fork Parquet or change compression for a theoretical sub-percent gain. Re-measure output only with many traits and after compute/decode changes shift the bottleneck.

## UK Biobank and All of Us input strategy

### UK Biobank

The standard imputed BGEN path is the closest fit to the current architecture. REGENIE recommends BGEN v1.2, 8-bit probabilities, BGI indexes, and chromosome-level parallelism for UKB-scale use: [REGENIE recommendations](https://rgcgithub.github.io/regenie/recommendations/).

Priorities:

1. Match REGENIE's BGEN statistical semantics and defaults.
2. Consume `.bgi` or a content-bound equivalent.
3. Add memory-aware chunk/trait buckets.
4. Inventory zlib versus zstd distributions and add GPU zstd only where needed.
5. Qualify autosomes first; make X support a separate explicit gate.

### All of Us

The complete All of Us short-read WGS release is provided as Hail VariantDataset (VDS), designed to represent sparse reference blocks and variant data at cohort scale: [All of Us VDS format](https://support.researchallofus.org/hc/en-us/articles/14927774297620-The-new-VariantDataset-VDS-format-for-All-of-Us-short-read-WGS-data).

A BGEN-only application can target selected/reduced All of Us callsets, but not the full native srWGS product without conversion.

**Recommended strategy**

- Define a `GenotypeSource`/`VariantChunkSource` contract independent of BGEN.
- Keep BGEN as the first optimized adapter.
- Build a supported Hail export bridge that writes a stable `g`-native, biallelic, packed chunk format plus index/metadata.
- Preserve sparse carrier representations for rare variants instead of densifying all WGS genotypes.
- Specify allele normalization, multiallelic decomposition, ploidy, missingness, INFO, and sample-order contracts.

A direct Rust reader for the full Hail VDS/Delta/Parquet ecosystem is likely a poor first investment. The bridge lets Hail perform source-native filtering/normalization while `g` owns a compact execution format.

## Minimum scientific qualification matrix

Before claiming drop-in replacement, require:

| Dimension | Required cases |
|---|---|
| Scale/covariates | N=2.5K, 50K, 500K, 1M; raw/standardized age, sex, PCs; near-collinear columns |
| Case imbalance | 50%, 5%, 1%, 0.1%; fixed 10/50/100 cases; complete and quasi-separation |
| Variant strata | MAC 0/1/2/4/5/49/50; common; INFO 0.1/0.8/1; allele frequency above 0.5 |
| Missingness | 0/1/20/100%; differential case/control; phenotype/covariate missingness; sparse boundary around 50% |
| Firth | Pseudo success; pseudo→NR; null fallback; partial/all null failure; variant failure; exact correction identity |
| Chromosomes | Autosomes; X PAR/non-PAR; `23`/`X`/`chrX` LOCO; Y; haploid and diploid-coded males |
| BGEN encoding | zlib/zstd/uncompressed; 8/16/32-bit; phased/unphased; SNP/indel; multiallelic policy |
| Alleles | REGENIE default and `--ref-first`; flips; palindromic alleles; duplicate IDs |
| Phenotypes | 0/1 and 1/2 case coding; quantitative; multiple missingness masks |
| Output | Exact row set, alleles, N, MAC, A1FREQ, INFO, failure/correction method, default filters |
| Backend | CPU oracle; JAX GPU; raw CUDA; packed/decoded; several chunk/tile buckets |

The oracle order should be:

1. exact variant row set and order;
2. exact allele orientation and sample count;
3. exact filters, MAC, INFO definition, and correction/failure state;
4. numeric comparison stratified by MAC, prevalence, INFO, and p-value tail;
5. exact source SHA and resolved-backend identity.

An aggregate maximum error over a common-variant 1KG corpus is not enough.

## Target-scale performance program

Every performance result should separate:

- fresh process;
- initialized process with cold compilation cache;
- hot same-process;
- single trait versus trait tile;
- score-only versus approximate Firth;
- zlib/zstd/host decoded;
- output included versus compute-only.

### Feasibility matrix

Run synthetic or approved real-data-shaped inputs at:

- N = 2.5K, 50K, 250K, 488K, and 1M;
- V/chunk = 2K, 4K, 8K, 16K where feasible;
- GPU memory = 32, 40, and 80 GB;
- traits = 1, 4, 8, 32;
- Firth candidates = 0, 64, 400, 900, capacity edge;
- prevalence/MAC strata from the scientific matrix.

Record:

- end-to-end variants·samples/s;
- variants/s and corrected variants/s;
- peak device memory and XLA temporary memory;
- read/decompress/pack/H2D/inflate/score/Firth/D2H/output time;
- queue backpressure and device idle time;
- compile/cache size and number of executables;
- exact output parity.

### Performance gates

A candidate optimization should pass all of:

1. exact row/filter/correction-state oracle;
2. stratified numeric tolerance;
3. target-scale peak-memory limit;
4. target-scale end-to-end improvement, not only a microbenchmark;
5. no unbounded compilation/HLO/cache growth;
6. no regression in fresh-process replacement mode unless resident mode is the explicit product contract.

## Prioritized implementation plan

### Phase 0 — repair the scientific contract

1. f64 rank-revealing covariate basis.
2. REGENIE-compatible null fit/fallback and phenotype-wide null-failure propagation.
3. Default MAC/filter behavior and correct posterior-probability INFO.
4. Exact allele orientation and 0/1 versus 1/2 coding policies.
5. Explicit autosome/X/multiallelic scope.
6. Exact-current-SHA qualification gate.

### Phase 1 — establish the replacement seam

1. `regenie-compat` CLI translator.
2. REGENIE `.regenie` text/log output sink.
3. Real unmodified UKB pipeline command goldens.
4. Mode-specific analysis plans and versioned compatibility policy.

### Phase 2 — make UKB geometry feasible

1. Two-phase capability and memory planning.
2. Automatic variant/trait buckets.
3. Candidate-only Firth decode/gather.
4. Fused or tiled packed score reduction.
5. Target-scale telemetry and qualification.

### Phase 3 — amortize and scale

1. Batch/resident execution lifecycle.
2. Persistent BGEN index and compatibility sidecar.
3. Deterministic process-per-GPU sharding.
4. Evidence-driven chunk reuse across phenotype groups.
5. GPU zstd if target-file inventory justifies it.

### Phase 4 — All of Us path

1. Source-neutral genotype chunk contract.
2. Hail VDS export/normalization bridge.
3. Sparse rare-variant/carrier representation.
4. AoU-scale parity and throughput matrix.

## What not to do yet

- Do not rewrite the entire JAX engine in raw CUDA.
- Do not move orchestration or output out of Rust.
- Do not create a separate compute engine for REGENIE compatibility.
- Do not claim a whole-pipeline speedup from hot `g` versus fresh REGENIE.
- Do not use N=2,504 results to select UKB chunk sizes or reject tiled score kernels.
- Do not deepen queues, add CUDA streams, or add pinned staging without UKB-scale exposed-time evidence.
- Do not retry AVX-512 or custom decompression ideas already rejected on the current workload unless the target-scale profile changes the bottleneck.
- Do not implement in-process multi-GPU before process-per-GPU variant sharding.
- Do not build a direct Rust Hail VDS stack before validating an export bridge.

## Final recommendation

The project should be treated as a **promising, performance-oriented Step 2 engine**, not yet as a REGENIE replacement. Keep the core layering. Make scientific compatibility and the resolved execution plan explicit, qualify the exact release commit, and change the GPU dataflow so score tests operate on packed data and only Firth candidates become dense.

The single most valuable near-term milestone is:

> Run an unmodified, supported REGENIE Step 2 command through a compatibility frontend on a 488K-sample autosomal BGEN; produce an exact-compatible row set and schema; pass a current-SHA scientific matrix; choose chunk/trait sizes automatically; and finish within a documented GPU-memory envelope.

Once that milestone is real, the existing Rust/JAX/CUDA boundary is good enough to support aggressive kernel-by-kernel optimization without destabilizing the product.
