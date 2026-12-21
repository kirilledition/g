# Workbench job preparation and execution

The Workbench runner prepares a local, isolated REGENIE Step 2 attempt from a
versioned manifest. It verifies input bytes, checks structural sample alignment,
chooses a smaller variant chunk when declared memory requires it, launches the
installed `g regenie` executable, and publishes only completed, validated outputs.
It imports neither JAX nor the native extension during preflight.

This package can be tested with synthetic and public inputs on this machine.
It has **not been qualified against All of Us data**. Run the first real-data
qualification inside the authorized workspace and retain every artifact there.
The runner does not select a scientific cohort, perform genotype QC, generate
ancestry covariates, or establish that a study design is statistically valid.

## Inputs and scientific scope

Prepare autosomal, biallelic diploid BGEN Layout 2 inputs and an Oxford `.sample`
file. Probability encoding, phasing, ploidy and missingness still undergo the
native reader's full validation when the engine starts. The bounded BGEN profiler
provides an encoding inventory, not a whole-file eligibility certificate.

Phenotype and covariate tables have `FID IID` identifiers and tab-separated
numeric columns. Missing values use empty fields, `NA`, `NaN`, `nan`, or `-9`. Binary phenotypes
use **1 for controls and 2 for cases**. Every selected phenotype must have enough
aligned, nonmissing samples; binary traits must retain both classes. Sample order
in these tables need not match the BGEN order. Duplicate sample pairs and
ambiguous `FID_IID` serialization are rejected.

Supply a genuine, genome-wide external REGENIE Step 1 LOCO prediction file for
each selected phenotype. The runner generates a prediction list pointing to the
verified local copies. A LOCO header begins `FID_IID` followed by unique serialized
sample keys; autosomal chromosome rows use `1` through `22` or `chr1` through `chr22`.
Additional genome-wide rows such as `X`, `chrX` or `23` are accepted and
normalized under the native LOCO grammar; this does not qualify sex-chromosome analysis.
Selected samples must have finite predictions. Structural checks do not prove
that predictions came from the intended study or a correctly executed Step 1.

The default sample policy is `per-phenotype`: each trait retains its own available
samples after phenotype and covariate alignment. The original native strict
resume identity is unchanged. A retry creates a new attempt rather than resuming
outputs copied from another VM.

## Manifest version 1

The following illustrates the exact schema. Replace the example paths,
checksums and byte sizes with those of your prepared files. The all-zero digests
are placeholders and will fail verification unless they match actual content.
No real participant identifiers or All of Us bucket paths are included.

```json
{
  "schema_version": 1,
  "dataset": {
    "name": "synthetic-pilot",
    "release": "fixture-v1",
    "reference_build": "GRCh38"
  },
  "inputs": {
    "bgen": {
      "uri": "/work/inputs/chr22.bgen",
      "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "size_bytes": 123456
    },
    "sample": {
      "uri": "/work/inputs/chr22.sample",
      "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "size_bytes": 1234
    },
    "pheno_file": {
      "uri": "/work/inputs/phenotypes.tsv",
      "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "size_bytes": 1234
    },
    "covar_file": {
      "uri": "/work/inputs/covariates.tsv",
      "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "size_bytes": 1234
    }
  },
  "predictions": [
    {
      "phenotype": "trait",
      "uri": "/work/inputs/trait.loco",
      "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "size_bytes": 1234
    }
  ],
  "analysis": {
    "trait_type": "quantitative",
    "phenotype_columns": ["trait"],
    "covariate_columns": ["age", "sex"]
  },
  "resources": {
    "device": "gpu",
    "cpu_threads": 8,
    "writer_threads": 2,
    "gpu_memory_gib": 16,
    "memory_fraction": 0.5,
    "max_chunk_variants": 16384
  },
  "output_uri": "/work/published"
}
```

Unknown or duplicate JSON fields are errors. Columns must begin with an ASCII
letter and contain at most 80 letters, digits, dots, underscores or hyphens;
`FID` and `IID` are reserved. Predictions must cover selected phenotypes exactly
once. Omit `covar_file` when `covariate_columns` is empty. The source dataset name,
release and reference build are explicit provenance labels, not automatic release
or genome-build validation.

For a CPU job use `"device": "cpu"` and declare `"memory_gib": 32` in resources.
For a binary job use `"trait_type": "binary"` and add this analysis setting:

```json
"binary": {
  "fallback_method": "firth_approximate",
  "p_threshold": 0.05
}
```

The version-one JSON manifest requires a threshold for both binary modes.
The value must be finite and strictly between zero and one in double
precision. The runner writes it to the generated TOML only for
`firth_approximate` and checks the exact threshold in the output plan.
A `score_only` run uses no candidate threshold. Optional
`resources.firth_batch_size` is a positive integer for binary jobs. When
approximate Firth is selected, the default uses a power-of-two batch no greater than 256 or
`max_chunk_variants`, reduced further when necessary to fit the declared
full-cohort preparation budget. An explicit batch that cannot fit is rejected.

## Preflight, profiling and execution

Use an explicit private work directory on sufficiently large local disk. It must
be owned by the current user and not writable by other users or groups. All
commands create a new owner-only attempt directory and print its path. They
leave existing attempts untouched. The source manifest and input files remain
unchanged.

```bash
python -m tooling.cli.workbench --config-name workbench_preflight \
  tool.manifest=/work/job.json tool.work_directory=/work/attempts

python -m tooling.cli.workbench --config-name workbench_profile \
  tool.manifest=/work/job.json tool.work_directory=/work/attempts \
  tool.profile_max_variants=128

python -m tooling.cli.workbench --config-name workbench_run \
  tool.manifest=/work/job.json tool.work_directory=/work/attempts
```

The repository also provides `just workspace-preflight`, `just workspace-profile`
and `just workspace-run` with the same overrides. In an installed Workbench
container, the `python -m` entrypoints are sufficient.

`preflight` hashes local sources, inspects the BGEN header, validates local sample,
phenotype, covariate and LOCO alignment when all inputs are local, and checks free
disk. For remote sources it checks cloud metadata, but reports content verification
as pending until localization. It never downloads GCS inputs. A remote BGEN means
sample count and output disk requirements cannot yet be determined; those checks
run again after localization.

`profile` localizes and verifies every input before bounded encoding inspection.
For a real `run`, the launcher loads the PyArrow Parquet reader and the
association schema after parsing the manifest, before checking remote inputs
or starting the engine. Install the [Workbench dependency group](workbench-deployment.md)
in the Python environment running the launcher. A separate engine environment
does not provide the launcher's dependencies. Preflight, profiling and dry
runs skip this import. Completed runs still validate every output part.

`run` performs localization, structural alignment, capacity planning and one
fresh native execution. Change `tool.runner_prefix` only when the executable
needs an explicit command prefix; it is a shell-free argument list, normally
`[g,regenie]`.

For a plan without cloud requests, input localization or engine execution:

```bash
python -m tooling.cli.workbench --config-name workbench_run \
  tool.manifest=/work/job.json tool.work_directory=/work/attempts \
  tool.dry_run=true
```

Dry-run still writes local manifest, preflight and status evidence and verifies
already-local source bytes. It does not download inputs, invoke `gcloud`, import
JAX, execute the engine, or publish outputs. A dry-run with remote inputs reports
those checks as pending rather than claiming success at validation.

## Memory and disk planning

The chunk estimator preserves the full cohort and reduces variant width. It
reserves one GiB for backend/compiler state, float64 design and per-trait arrays,
eight shared chunk matrices (`float32` for QT and `float64` for BT), two
`float32` matrices per selected trait and additional Firth workspace.
The estimator covers dense binary dosage on CPU and GPU because the
delivery format can remain unknown until native preflight.
Both modes reserve eight extra bytes per variant and trait for
double-precision `CHISQ` and `LOG10P`.

For approximate Firth, each trait retains a `float64` weighted projection
matrix and a vector of square-root weights alongside the score state.
The estimator counts all grouped candidate lanes up to the native per-trait
capacity of 1024 (also set in the generated TOML), padded to the solver
batch width. For each padded lane it budgets the gathered projection,
one projection coordinate per covariate including the intercept, and eight
additional `float64` values per sample for preparation. It reserves eight
more `float64` values per sample in each lane of one solver batch. These
allowances cover double-precision residuals and solver validation even though
selected dosages and the inner coefficient proposal still use `float32`.
The larger estimate can reduce the chosen chunk width or automatic batch size.

The native engine pads final or chromosome-tail chunks to the chosen width,
so the estimate uses the full width even for a short tail. Trait-by-chunk indices
also remain within the engine's signed 32-bit index domain. It caps the estimate
at the declared memory multiplied by
`memory_fraction`, which must be positive and at most 0.8. A configuration unable
to accommodate even one estimated variant is rejected.

### Firth candidate limit

Approximate Firth also needs room for the candidates selected by the score test.
For a group of T traits, the engine can accept up to 1024 × T candidates in
a wide chunk. A chunk can fit the memory budget and still exceed this limit.
When the planned width exceeds 1024, `capacity.firth_candidate_warning` in
`preflight.json` and `firth_candidate_warning` in `capacity.json` describe this
risk. The field is null for narrower chunks, widths of exactly 1024, quantitative
traits and score-only runs. A preflight without a local BGEN header can leave
the entire capacity plan pending.

If the engine exits unsuccessfully, check `engine.stderr.log` for the actual
cause. The runner repeats any candidate warning in `status.json` on a nonzero
engine exit. If the aggregate Firth candidate count exceeded capacity,
start a fresh attempt with `resources.max_chunk_variants` set to 1024 or less
and keep the same `p_threshold`. This width accommodates every possible
candidate in the chunk. The memory estimate still applies.
`resources.firth_batch_size` controls solver batches. Changing it cannot raise
the candidate limit. Workbench sets `firth_candidate_capacity` itself in the
generated TOML.

This is a **conservative working-set heuristic, not an out-of-memory guarantee**.
Compiler temporaries, genotype encodings, allocator fragmentation, simultaneous
phenotype groups, driver allocations and other processes can change actual use.
The declaration is not a hardware probe. Qualify real cohort sizes and monitor
both host and GPU memory before increasing widths or trait concurrency. Do not
reduce the cohort implicitly to make a job fit.

GPU subprocesses request CUDA explicitly, enable float64, disable JAX's initial
GPU preallocation, and use the declared memory fraction for its allocator setting.
CPU/BLAS thread counts and the local trusted compilation cache are explicit. The
runner does not change the engine's statistical or GPU compiler precision policy.
Never share the compilation cache with untrusted writers.

The disk preflight reserves all localized input bytes, three estimated output
copies at 512 bytes per variant per trait, and two GiB of compilation headroom.
Actual files can be larger, especially when identifiers are long. The launch
checks free local disk again after a remote BGEN has been localized. Keep enough
space on a separate local publication filesystem as well; the final copy fails
without replacing a previous published attempt if that filesystem fills.

## GCS localization and publication

Each input URI may instead be a literal `gs://bucket/object` with the same
SHA-256 and byte size. An optional `generation` is a positive decimal **string**:

```json
{
  "uri": "gs://example-workspace/prepared/chr22.bgen",
  "generation": "1234567890123456",
  "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "size_bytes": 123456
}
```

Queries, wildcard patterns, traversal components and embedded generation suffixes
are rejected. GCS mode requires the external authenticated Google Cloud CLI.
Optional `tool.billing_project=PROJECT` supplies its requester billing project.
Authentication and workspace permissions remain platform responsibilities.

The runner describes the pinned generation, or resolves the current generation
once, and downloads `gs://bucket/object#GENERATION` into a `.partial` file. It
disables automatic content-encoding decompression and verifies SHA-256 and byte
size before making that input available to the engine.
The resolved generation is recorded in provenance. It never substitutes a newer
generation after a failed download. Partial inputs remain diagnostic artifacts.
[Cloud CLI copy contract](https://docs.cloud.google.com/sdk/gcloud/reference/storage/cp).

Set `output_uri` to an authorized workspace `gs://bucket/prefix` to publish there.
Every attempt uses a unique child prefix. Each upload uses a create-only
precondition and must pass server-observed size and MD5 verification; a missing
MD5 fails closed. The upload subprocess disables parallel composite uploads
through a process-local Cloud CLI environment setting, leaving the user's saved
CLI configuration unchanged. All data and provenance files are verified
before the `COMMITTED.json` marker is sent last.
[Generation preconditions](https://docs.cloud.google.com/storage/docs/request-preconditions).

Cloud publication is not an atomic directory transaction. A failed transfer can
leave partial objects without a commit marker. A lost acknowledgement during the
last upload can leave an unconfirmed commit marker; failed attempt status records
`publication_committed: null` after publication has started. Treat an uncertain
attempt as requiring inspection, and start a new attempt for a retry. No cloud
success is returned unless every verification finishes.

Local publication copies and verifies the complete bundle into a hidden sibling
directory and renames it on the same filesystem. The destination appears with the
commit marker and all files together. Existing destinations are never reused.

## Evidence and remaining qualification

Each attempt retains the input manifest, verified local inputs, generated TOML,
relative LOCO list, alignment and capacity reports, provenance, engine stdout and
stderr, native output directories and a terminal `status.json`. Cancellation
forwards an interrupt to the isolated engine process group, including launcher
descendants, and allows up to 30 seconds for native chunk commits to be preserved
before killing any remaining group members. A second interrupt skips the
remaining grace period and forces group shutdown immediately. Failed attempts
remain intact.

Publication requires exactly the expected completed phenotype manifests,
the requested analysis and correction mode, contiguous chunk coverage, safe
paths and the `execution_plan_hash_sha256_v2` binding. Older outputs require
a fresh run. The runner recomputes each plan digest, checks each footer
against the plan and committed chunks, and compares the complete file with
the native writer's `part_sha256` entry. Any retained per-part recovery
receipt must agree with the same entry.

The runner also checks each native plan against the job and the localized
inputs before creating a bundle. For each phenotype, `alignment.json` records
`selected_sample_counts` and `selected_sample_fingerprints`. The latter uses
the native `sample-set-v1` encoding of the selected zero-based Oxford row
indices and ordered FID and IID strings. Keep these hashes private. A matching
sample count alone cannot establish that two selections contain the same people.
An individual variant can still have fewer observations because of missing calls.

The native plan must use per-phenotype selection and the requested covariate
order with an intercept. The runner verifies the SHA-256 and size of SAMPLE,
phenotypes, optional covariates, the generated prediction list and each named
LOCO in the group sharing that exact selection. It checks the opened BGEN's
paths, size, device, inode and timestamps on the execution host and separately
verifies the localized file bytes before and after execution. A mismatch
stops publication. These checks cannot establish that the submitted LOCO
files were trained on the intended cohorts or assigned correctly in the job.

The runner decodes all columns in batches of at most 65,536 rows. It checks
the ordered [Step 2 schema](output-files.md), decoded row counts, frequency
and observation ranges, and consistency between correction labels and
statistics. Both modes require `Float64` for `CHISQ` and `LOG10P` and
`Float32` for `BETA` and `SE` in every part. Recompute earlier outputs
with four single-precision statistics before publication. The runner
checks the [binary plan policies](resume-and-manifest.md), including
`oriented_before_rounding_all_widths_v2` for BT dosage. Packed8 plans
omit this dosage field.

Failed binary rows must have `NaN` in all four statistics. A failed QT
row can retain a finite `BETA`. When approximate Firth is requested,
a successful score row above the log-scale cutoff is inconsistent with
the requested threshold. Equality is allowed. Corrected statistics can
fall on either side of the cutoff. Verifying every selection requires
paired score-only results.

A damaged page, a missing column
or an inconsistent result prevents publication. These checks establish
structural integrity. Numerical agreement with REGENIE needs a separate run.
Budget for a full read of the results during validation and another read for
the file inventory.

The successful bundle contains outputs, logs and provenance, excludes localized
source inputs and cache, and carries a hashed file inventory in `COMMITTED.json`.

Treat **all generated bundles, logs, paths, identifiers, predictions and summary
statistics as restricted workspace artifacts**. The commit marker explicitly does
not certify external export safety. Apply the actual platform dissemination rules
before any export. No automated blanket export decision is made.

On All of Us, pin the actual release, apply release-specific exclusions and QC,
prepare the intended ancestry/relatedness design, execute external Step 1, and
compare quantitative and binary Step 2 results with REGENIE. Then qualify full
cohort memory, missing-call decode throughput, interrupted-job behavior, input
localization, cloud permissions and cost. These tasks need authorized workspace
access and remain separate from local synthetic validation.
