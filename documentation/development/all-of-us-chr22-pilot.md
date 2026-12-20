# All of Us LDL-C chromosome 22 pilot

Run this inside a CDRv9 **Controlled Tier** Verily Researcher Workbench workspace. The deliverable is one private three-row comparison for LDL-C: official REGENIE on CPU, `g` on CPU and `g` on GPU. The proposed engineering workload is 2,000 eligible people and at most 10,000 common chromosome 22 variants, one run per implementation. The SQL and commands require qualification on real Workbench data. The size, machine types and hours below are planning assumptions.

## Inputs to resolve inside Workbench

Use release `C2025Q4R6` and GRCh38. The 535,662 srWGS participants reported for the release are the source population. The LDL cohort depends on the EHR, QC and genotype intersections. The release provides ACAF hard calls; these do not test fractional imputation dosages. [Data dictionary and genomic file paths](https://support.researchallofus.org/hc/en-us/articles/360033200232-Data-Dictionaries) · [Genomic formats](https://support.researchallofus.org/hc/en-us/article_attachments/52660257034132) · [Known issues](https://support.researchallofus.org/hc/en-us/articles/55601040030868-All-of-Us-Genomics-Multi-omics-Quality-Report-Known-Issues)

| Private input | Source and checks |
| --- | --- |
| Original chr22 BGEN, Oxford sample, indexes if used | Under `gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/acaf_threshold/bgen/`. Resolve the chr22 filenames in the dictionary and object listing. Record URIs, generations, sizes and checksums for each object before localization. Verify source allele order against the matching release PVAR and GRCh38. |
| Genetic eligibility and mapping | Use the srWGS `aux/qc/`, `aux/ancestry/` and `aux/relatedness/` resources under `wgs/short_read/snpindel/`. Apply release sample QC and remove IDs in `v9/known_issues/v9_known_issue_8_wgs.txt`. For this pilot also exclude low-coverage samples from issue 1 and the release relatedness removal list. Preserve the original lists and intersection counts. Supply **eligible.tsv** with unique `person_id FID IID PC1 PC2 PC3 PC4 PC5` (tab-separated) for eligible srWGS participants. Supply **identity.tsv** covering all source chr22 sample pairs, with `source_FID source_IID FID IID`, and **exclusions.tsv** with canonical `FID IID`. Preserve IDs as strings and check mappings against both sample files before export. |
| Genome-wide Step 1 genotypes | A local QC-selected canonical-ID PLINK2 PGEN/PVAR/PSAM fileset and one marker-ID list spanning all 22 autosomes. Use an existing qualifying panel or assemble one from the v9 ACAF PGEN shards as shown below. Use common, LD-pruned, biallelic SNPs with good call rates, e.g. 50,000 across all autosomes for the pilot. Record the thresholds, pruning parameters, final per-chromosome counts, identities and hashes. Select the same pilot participants as for Step 2. Where source formats are affected by known issue 2, mask the published chr4 and chr19 intervals. |
| Software and directories | Pin the reviewed commit, official unmodified REGENIE binary, PLINK2 build and `g` wheel. Follow the [app installation instructions](../public/workbench-deployment.md). The phenotype helper and paper matrix use the locked **dev** group in addition to workbench dependencies. Use owner-only workspace directories and a new output destination per attempt. |

For the commands below, export `PILOT` as an absolute private working directory without whitespace or a trailing slash. Place the reviewed TSV inputs in `$PILOT/inputs`. Set `SOURCE_BGEN`, `SOURCE_SAMPLE` to the verified local source files, `SOURCE_REF_ORDER` to the verified PLINK `ref-first` or `ref-last`, `STEP1_PGEN` to the prepared all-autosome PLINK prefix, `STEP1_MARKERS` to its marker list, and `REGENIE` to the absolute path of the official executable. Run shell blocks in Bash from the repository root with the isolated Python environment and `g` on `PATH`. The researcher supplies the private ID crosswalk, reviewed genomic QC resources and either the Step 1 panel or the per-chromosome PGEN source prefixes.

## CPU app: synthetic rehearsal and source inspection

For this pilot, include both locked groups when following the
[app setup](../public/workbench-deployment.md#install-in-an-existing-workbench-app).
The phenotype preparation and statistical comparison import Polars from
`dev`. Use the same setup in each app, with the reviewed source as the
current directory. Set `PILOT_WHEEL` to the absolute path of the approved
wheel. Synchronize before installing it, since a later sync can remove a
separately installed wheel. Check GPU visibility only in the GPU app.

```bash
set -euo pipefail
umask 077
UV_PROJECT_ENVIRONMENT=.venv-workbench uv sync --python 3.14.7 --locked \
  --no-default-groups --group workbench --group dev --no-install-project
uv pip install --python .venv-workbench/bin/python --no-deps "$PILOT_WHEEL"
export PYTHONPATH="$PWD" PATH="$PWD/.venv-workbench/bin:$PATH"
JAX_PLATFORMS=cpu python -c 'import jax, polars, g._core; print(jax.devices("cpu"))'
```

```bash
set -euo pipefail
umask 077
mkdir -p "$PILOT/inputs" "$PILOT/attempts" "$PILOT/step1"
python -m tooling.cli.workbench_demo --config-name workbench_demo \
  "tool.output_directory=$PILOT/demo"
for trait in quantitative binary; do
  python -m tooling.cli.workbench --config-name workbench_run \
    "tool.manifest=$PILOT/demo/$trait.job.json" "tool.work_directory=$PILOT/attempts"
done
python -m deploy.workbench.check_demo "$PILOT/demo"
python - "$SOURCE_BGEN" "$SOURCE_SAMPLE" > "$PILOT/source-prefix.json" <<'PY'
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tooling.workbench import profile
print(json.dumps(asdict(profile.profile_bgen(Path(sys.argv[1]), max_variants=100,
                                             sample_path=Path(sys.argv[2]))), indent=2))
PY
```

The demo must commit 32 results for each trait, with N=118 at missing-call sites and N=128 elsewhere. The 100-record inspection gives the source layout, compression, precision, phasing, ploidy and observed missingness. Confirm native full-file validation when running the prepared analysis. Record the decoding path selected on the **actual analysis BGEN**. One missing call anywhere can route its decoding to CPU while association still runs on GPU. Keep missing calls through preparation. Distinguish measured decode routing from prefix-based predictions.

## CPU app: phenotype, sample and genotype preparation

The query in `deploy/workbench/ldlc_pilot.sql` freezes six LDL-C LOINC codes and their accepted units. It takes the median on the most recent eligible day, converts mmol/L to mg/dL and divides by 0.7 for recorded active statin exposure on that date. It returns adult participants with usable age and sex at birth. Record the resolved OMOP concept IDs, units, active-exposure count and same-day ties inside Workbench. This is a protocol adaptation with explicit choices for ties, medication coverage and age eligibility. [Published LDL-C protocol](https://doi.org/10.1038/s41586-023-06957-x) · [Statin adjustment](https://doi.org/10.1186/s13059-025-03698-0)

Set `BILLING_PROJECT` to the authorized workspace project, `PRIVATE_TABLE` to a fresh `workspace-project:authorized_dataset.table` in a compatible BigQuery location, and `PRIVATE_CSV_URI` to a fresh object under the workspace bucket. Inspect the dry-run bytes first. The example query ceiling is 1 TiB. Increase the estimate and review the budget if the dry run exceeds that size. Export the entire small result table into the workspace and keep the CSV private.

```bash
bq --project_id="$BILLING_PROJECT" query --use_legacy_sql=false --dry_run \
  < deploy/workbench/ldlc_pilot.sql
bq --project_id="$BILLING_PROJECT" query --use_legacy_sql=false \
  --maximum_bytes_billed=1099511627776 --destination_table="$PRIVATE_TABLE" \
  < deploy/workbench/ldlc_pilot.sql
bq --project_id="$BILLING_PROJECT" extract --destination_format=CSV "$PRIVATE_TABLE" "$PRIVATE_CSV_URI"
gcloud storage cp "$PRIVATE_CSV_URI" "$PILOT/inputs/ldlc.csv"
python -m deploy.workbench.prepare_ldlc_pilot --sample-count 2000 \
  --measurements "$PILOT/inputs/ldlc.csv" --eligible-samples "$PILOT/inputs/eligible.tsv" \
  --exclusions "$PILOT/inputs/exclusions.tsv" \
  --out "$PILOT/trait"
```

Keep the `adult_at_ldl` column from the SQL export. It tests whether the
measurement date is on or after the 18th birthday. The helper accepts
case-insensitive `TRUE` and `FALSE`, excludes false rows and rejects missing
or invalid flags. The regression still uses age in days divided by 365.2425.
That value can be slightly below 18 on the birthday. Legacy files without
the flag retain the original numeric `age_at_ldl >= 18` eligibility rule.
Record which export was used and regenerate both steps if eligibility changes.

Use the same canonical `FID` and `IID` exclusion list during both phenotype
and genotype preparation. The helper applies it before sampling, fitting
and ranking. Supply either `FID` or a leading `#FID` as the family column.
Including both is ambiguous and stops preparation. Keep the header for an
empty list. Omitting `--exclusions`
retains the previous assumption that eligibility has already been filtered.
If an exclusion changes, regenerate the cohort and refit both steps.

The helper intersects on a unique person ID, samples deterministically after sorting with the locked Polars version, and fits LDL-C on intercept, age and sex within the selected cohort. It converts residuals to normal scores using average tied rank and $(r-0.5)/N$. Both Step 1 and Step 2 use the same transformed trait, canonical IDs and first five genetic PCs. The helper rejects undersized cohorts, rank-deficient regressions and residuals with no variation above floating-point precision.

Prepare the chromosome 22 sample, preserving source missingness. Time this separately. Supply a reviewed list `chr22-candidates.txt` of unique biallelic diploid variant IDs from chr22 (for example, 25,000 SNPs spread across the chromosome selected independently of association). Verify ploidy before setting the assertion below. The final PLINK filter applies to the phenotype-complete, unrelated pilot sample. Requiring MAF above 0.05 by a small epsilon excludes exactly 5% at this sample size. Record variant losses, allele/dosage and missingness checks across the conversion.

```bash
python -m tooling.cli.data --config-name data_all_of_us \
  tool.mode=execute tool.source_format=bgen "tool.input_bgen=$SOURCE_BGEN" \
  "tool.input_sample=$SOURCE_SAMPLE" "tool.bgen_reference=$SOURCE_REF_ORDER" tool.confirm_diploid=true \
  "tool.identity_map=$PILOT/inputs/identity.tsv" "tool.keep_file=$PILOT/trait/keep.tsv" \
  "tool.release_exclusion_files=[$PILOT/inputs/exclusions.tsv]" \
  "tool.phenotype_file=$PILOT/trait/phenotypes.tsv" 'tool.phenotype_columns=[LDLC]' \
  "tool.covariate_file=$PILOT/trait/covariates.tsv" 'tool.covariate_columns=[PC1,PC2,PC3,PC4,PC5]' \
  "tool.variant_extract_file=$PILOT/inputs/chr22-candidates.txt" tool.release_label=C2025Q4R6 \
  tool.hash_genotype_inputs=true tool.threads=8 tool.memory_megabytes=16384 \
  "tool.output_directory=$PILOT/prepared"
python - "$PILOT" <<'PY'
from pathlib import Path
import sys
from tooling.data import all_of_us_inputs

root = Path(sys.argv[1])
ranked = all_of_us_inputs.read_cohort_list(root / "trait/keep.tsv")
prepared = all_of_us_inputs.read_cohort_list(root / "prepared/cohort.keep.tsv")
if len(ranked) != 2000 or prepared != ranked:
    raise SystemExit("Resolve eligibility and regenerate the phenotype before Step 1.")
PY
plink2 --pfile "$PILOT/prepared/genotypes" --chr 22 --nonfounders \
  --maf 0.05000001 --geno 0.05 --hwe 1e-15 --write-snplist --out "$PILOT/pass"
plink2 --pfile "$PILOT/prepared/genotypes" --extract "$PILOT/pass.snplist" \
  --thin-count 10000 --seed 20261201 --export bgen-1.2 ref-first bits=8 id-paste=fid,iid \
  --out "$PILOT/chr22"
```

Before scheduling association, set `ANALYSIS_BGEN="$PILOT/chr22.bgen"` and
run the [native probability scan on CPU](../public/workbench-input-profile.md#checking-all-stored-probabilities-on-cpu)
from the reviewed checkout if the Rust build is available. Save the result
alongside the hash of the prepared input. For the four-trait panel use
`ANALYSIS_BGEN="$PANEL/chr22.bgen"`. Record a skipped scan explicitly.
The Python prefix inventory leaves probability values unchecked.
Also [check phasing on every prepared variant](../public/workbench-input-profile.md#checking-phase-before-a-regenie-comparison)
before using REGENIE. The PLINK export above can retain phase from PGEN.

**If a matching training panel is unavailable**, assemble it from the 22 PGEN shards. Under `$PILOT/inputs`, supply `pgen-prefixes.txt` with one private readable absolute PGEN prefix per line in chromosome order, and confirm their PSAM source ID conventions match `source.keep.tsv`. Use GRCh38 ACAF PGEN with verified variant IDs. This example computes MAF, call rate and HWE on the selected unrelated cohort, prunes at `r²=0.2` in 200 kb windows, then selects up to 50,000 training markers. Keep the logs and marker hashes. Record step-specific costs; if the source shards must all be copied to disk, revise the disk and timing estimates first.

```bash
set -euo pipefail
# Provide one exact ID per line without a header, blank lines or duplicates.
# For affected shards use reviewed, chromosome-specific variant IDs from
# the published intervals, before pruning or thinning. For each unaffected
# shard document why no variants need removal and supply an empty list.
for chromosome in 4 19; do
  test -f "$PILOT/inputs/issue2-chr$chromosome.ids"
done
sha256sum "$PILOT/inputs/issue2-chr"{4,19}.ids > "$PILOT/issue2.sha256"
mapfile -t sources < "$PILOT/inputs/pgen-prefixes.txt"
test "${#sources[@]}" -eq 22
panel="$PILOT/training"
mkdir "$panel"
for chromosome in $(seq 1 22); do
  prefix="${sources[chromosome - 1]}"
  source_args=(--pfile "$prefix")
  if [[ -f "$prefix.pvar.zst" && ! -f "$prefix.pvar" ]]; then source_args+=(vzs); fi
  compact="$panel/chr$chromosome"
  mask=""
  if [[ "$chromosome" == 4 || "$chromosome" == 19 ]]; then
    mask="$PILOT/inputs/issue2-chr$chromosome.ids"
  fi
  if [[ -s "$mask" ]]; then
    LC_ALL=C sort "$mask" > "$compact.issue2.expected"
    LC_ALL=C sort -cu "$compact.issue2.expected"
    plink2 "${source_args[@]}" --chr "$chromosome" --extract "$mask" \
      --write-snplist --out "$compact.issue2"
    LC_ALL=C sort "$compact.issue2.snplist" > "$compact.issue2.observed"
    cmp "$compact.issue2.expected" "$compact.issue2.observed"
    source_args+=(--exclude "$mask")
  fi
  plink2 "${source_args[@]}" --chr "$chromosome" --keep "$PILOT/prepared/source.keep.tsv" \
    --snps-only just-acgt --min-alleles 2 --max-alleles 2 --rm-dup exclude-all \
    --maf 0.05 --geno 0.02 --hwe 1e-15 --make-pgen --out "$compact"
  if [[ -s "$mask" ]]; then
    awk 'NR == FNR {masked[$1] = 1; next}
         !/^#/ && ($3 in masked) {print "Masked variant survived filtering" > "/dev/stderr"; exit 1}' \
      "$mask" "$compact.pvar"
  fi
  plink2 --pfile "$compact" --indep-pairwise 200kb 1 0.2 --out "$compact.ld"
  plink2 --pfile "$compact" --extract "$compact.ld.prune.in" \
    --update-ids "$PILOT/prepared/identity.update.tsv" --make-pgen --sort-vars --out "$compact.pruned"
  echo "$compact.pruned" >> "$panel/merge-list.txt"
done
export STEP1_PGEN="$panel/all" STEP1_MARKERS="$panel/train.snplist"
plink2 --pmerge-list "$panel/merge-list.txt" pfile --sample-inner-join --out "$STEP1_PGEN"
plink2 --pfile "$STEP1_PGEN" --thin-count 50000 --seed 20261201 --write-snplist --out "$panel/train"
sha256sum --check "$PILOT/issue2.sha256"
```

Check the eligible participants, marker coverage across all 22 autosomes and the variant counts in the pruned panel before fitting Step 1. For chr4 and chr19, compare the mask counts to the PLINK extraction logs. The checks above confirm that every listed variant belongs to the source shard and is absent from its filtered PVAR. They cannot detect variants omitted when preparing the lists. Verify coverage of the published intervals separately.

```bash
sha256sum "$REGENIE" "$(command -v plink2)" "$STEP1_PGEN".{pgen,pvar,psam} \
  "$STEP1_MARKERS" "$PILOT/prepared/regenie.keep" "$PILOT/trait/"{phenotypes,covariates}.tsv \
  "$PILOT/inputs/"{identity,exclusions}.tsv "$PILOT/chr22."{bgen,sample} \
  > "$PILOT/training-inputs.sha256"
"$REGENIE" --step 1 --qt --pgen "$STEP1_PGEN" --extract "$STEP1_MARKERS" \
  --keep "$PILOT/prepared/regenie.keep" --phenoFile "$PILOT/trait/phenotypes.tsv" --phenoColList LDLC \
  --covarFile "$PILOT/trait/covariates.tsv" --covarColList PC1,PC2,PC3,PC4,PC5 \
  --bsize 1000 --threads 8 --out "$PILOT/step1/ldlc"
sha256sum --check "$PILOT/training-inputs.sha256"
```

Match the 2,000 selected pairs in the keep file against the training PSAM
and the LOCO header. Verify the analyzed sample count in the Step 1 log and
record the final training marker counts per autosome. Inspect `ldlc_pred.list`
for a single LDLC entry with an **absolute path** to its finite genome-wide
LOCO file. Verify the chr22 predictions against the Step 1 run and preserve
the files and hashes across app sessions. Never use the demo's zero predictions here.

```bash
predictions="$PILOT/step1/ldlc_pred.list"
test "$(awk 'NF {count++} END {print count+0}' "$predictions")" -eq 1
loco=$(awk '$1 == "LDLC" && NF == 2 {print $2}' "$predictions")
[[ "$loco" = /* && "$loco" = "$PILOT/step1/ldlc_1.loco" && -s "$loco" ]]
(cd "$PILOT" && sha256sum step1/{ldlc_pred.list,ldlc_1.loco} chr22.{bgen,sample} \
  trait/{keep,phenotypes,covariates}.tsv > step2-inputs.sha256)
```

## GPU app: one comparative run

Use a CUDA-capable Workbench JupyterLab app and the same reviewed revision.
Restore the seven files and the original `step2-inputs.sha256` under the
GPU app's private `PILOT` directory, preserving their relative paths.
Check **these local copies** before creating a fresh prediction list with
the GPU app's absolute path. Keep the original list unchanged. Rebuild
the synthetic demo locally so its absolute manifest paths match this app.
The GPU manifests below declare a 16 GiB budget on the example 24 GiB L4.
Adjust it to the available memory on the actual GPU. The shipped WDL requests CPU.

```bash
set -euo pipefail
umask 077
(cd "$PILOT" && sha256sum --check step2-inputs.sha256)
[[ "$PILOT" = /* && "$PILOT" != *[[:space:]]* ]]
mkdir "$PILOT/step2"
printf 'LDLC %s\n' "$PILOT/step1/ldlc_1.loco" > "$PILOT/step2/ldlc_pred.list"
(cd "$PILOT" && sha256sum step2/ldlc_pred.list > step2/predictions.sha256)
python -c 'import jax; print(jax.devices("gpu"))'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$PILOT/gpu.csv"
mkdir -p "$PILOT/gpu-attempts"
python -m tooling.cli.workbench_demo --config-name workbench_demo "tool.output_directory=$PILOT/gpu-demo"
for trait in quantitative binary; do
  jq 'del(.resources.memory_gib) | .resources += {"device":"gpu", "gpu_memory_gib":16}' \
    "$PILOT/gpu-demo/$trait.job.json" > "$PILOT/gpu-demo/$trait.gpu.job.json"
  python -m tooling.cli.workbench --config-name workbench_run \
    "tool.manifest=$PILOT/gpu-demo/$trait.gpu.job.json" "tool.work_directory=$PILOT/gpu-attempts"
done
python -m deploy.workbench.check_demo "$PILOT/gpu-demo"
python - "$PILOT" <<'PY'
import json
from pathlib import Path
import sys
from tooling.workbench import profile
root = Path(sys.argv[1]).resolve()
manifest = {
    "dataset": "CDRv9 LDL-C chr22 engineering pilot", "chromosomes": ["22"], "sample_count": 2000,
    "expected_variant_count": profile.read_header(root / "chr22.bgen").variant_count,
    "bgen": "chr22.bgen", "sample": "chr22.sample", "covariates": "trait/covariates.tsv",
    "covariate_columns": ["PC1", "PC2", "PC3", "PC4", "PC5"], "qt_column": "LDLC",
    "qt_phenotypes": "trait/phenotypes.tsv", "qt_predictions": "step2/ldlc_pred.list",
}
with (root / "ldlc-matrix.json").open("x") as output:
    json.dump(manifest, output, indent=2)
PY
(cd "$PILOT" && sha256sum --check step2-inputs.sha256 step2/predictions.sha256)
/usr/bin/time -v -o "$PILOT/matrix-resources.txt" \
  python -m tooling.benchmark.paper_matrix --inputs "$PILOT/ldlc-matrix.json" \
  --out "$PILOT/ldlc-comparison-01" --regenie "$REGENIE" --threads 4 --modes qt
```

This minimal manifest is for exploration. It leaves `verified_loco.qt=false`.
The preparation hashes cover the files produced before the final PLINK export.
Check the final BGEN and sample digests in `training-inputs.sha256` before
Step 2, including when the apps use different paths. For a publication run,
preserve an independently verified ordered FAM export for the final chr22 BGEN,
and freeze the 2,000-sample count, hashes and Step 1 receipt as described in the
[strict comparison protocol](regenie-parity-suite.md#strict-publication-comparison).
For strict comparisons use the original `step1/ldlc_pred.list` and its
absolute `step1/ldlc_1.loco` target at the recorded Step 1 output prefix.
The rewritten `step2/ldlc_pred.list` above is for the exploratory run.
If the original paths are unavailable after relocation, repeat the preparation
at the new paths. Retain both records in the authorized workspace. Review
the final strict manifest and store its SHA-256 separately there. Run the
matrix with `--strict --inputs-sha256 "$INPUTS_SHA256"` using that recorded
digest and a new output directory.

For large result tables, the matrix can use
[SQLite comparisons](regenie-parity-suite.md#comparing-large-result-tables)
with `--parity-scratch PATH`. Keep this private local directory inside the
authorized workspace. Include temporary database space in disk planning
and check for leftover files after an interrupted attempt.

Check three process outcomes and both comparisons against REGENIE. Expect equal variant keys, alleles, N and nonfinite masks. Pre-register the paper matrix tolerances. Inspect any sign or significance discordance and summarize discrepancies against MAC, missingness and signal strength. Save per-cell wall time, peak RAM/VRAM, CPU threads, chunk size, source and exported BGEN routes, GPU/driver, compile and file-cache state, bytes localized, durable outputs and actual billed hours. For GPU memory, sample `nvidia-smi` during the run; the process-level `time` summary does not measure VRAM. With a single run, report engineering comparability and observed timing only. All three cells here run on the GPU VM for a common technical environment; price-isolated CPU-vs-GPU comparisons need separate machines.

## Extension after the LDL-C pilot

Rehearse the four quantitative traits on local 1000 Genomes genotypes with
simulated measurements first. For a Controlled Tier analysis, confirm project
scope, phenotype definitions, measurement dates, units, transformations,
exclusions, marker selection and the new cost estimate before expanding
beyond LDL-C. The LDL-C helper selects people with usable LDL-C. Using that
list for the panel would lose people who have only the other measurements.

Use a separate private `PANEL` directory. Prepare the BGEN and matching Oxford
SAMPLE for the approved panel after exclusions. Compare every ordered pair
with an independent export. Supply a tab-separated table with `FID IID LDLC
HDLC TG TC` for LDL-C, HDL-C, triglycerides and total cholesterol and a
separate table with the same keys and the selected covariates. Use `NA` for
missing measurements. The following command reads these prepared inputs
without fitting models or changing measurements.

```bash
set -euo pipefail
umask 077
selection=(
  --bgen "$PANEL/chr22.bgen" --sample "$PANEL/chr22.sample"
  --phenotypes "$PANEL/phenotypes.tsv" --traits LDLC HDLC TG TC
  --covariates "$PANEL/covariates.tsv" --columns PC1 PC2 PC3 PC4 PC5
)
python -m tooling.workbench.trait_samples "${selection[@]}" --out "$PANEL/masks"
```

Each headerless `TRAIT.keep` gives the physical SAMPLE order for that trait.
A missing phenotype row, a missing selected covariate or an absent covariate
row excludes the participant from the affected analyses. The private
`summary.json` reports counts, pairwise and common intersections, ordered
sample fingerprints and groups of identical masks. Equal counts can describe
different people. If the BGEN embeds sample IDs, the helper checks every
entry against SAMPLE in physical order, including excluded rows. Use a
consistent `FID_IID` encoding or unique IIDs throughout. Without embedded IDs
the helper can only check the header and count against SAMPLE. Always verify
the independent export, allele order and genotype content.

Train each trait separately using its own `--keep` on the same genome-wide
training panel. Archive the PGEN, PVAR, PSAM, filter lists, hashes, commands,
logs and LOCO evidence as above. Write one line per trait in
`$PANEL/predictions.list` with its name and absolute LOCO path. Before
starting Step 2, verify the predictions against the Step 1 receipts and
check coverage for every trait.

```bash
predictions=(--predictions "$PANEL/predictions.list" --require-chromosome 22)
python -m tooling.workbench.trait_samples "${selection[@]}" "${predictions[@]}" \
  --out "$PANEL/loco-check"
for trait in LDLC HDLC TG TC; do
  cmp "$PANEL/masks/$trait.keep" "$PANEL/loco-check/$trait.keep"
done
```

Keep the original genome-wide LOCO row order. The comparison requires a
nonempty first row and checks each row label against its physical position
after the header, counting blank lines. The flag above also requires a
populated 22nd row for chromosome 22. Repeat `--require-chromosome` for each
additional target. A stand-alone g run can locate rows by their labels even
when the order differs.

Use the same wide input tables for one Workbench job with all four traits
and per-phenotype inclusion and for each single-trait REGENIE Step 2 run.
Let each reference derive inclusion from the inputs. Keep the full
intersection as a separate control.

For each REGENIE version and trait, create a fresh directory
`$PANEL/reference-$version/$trait`. Run Step 2 with the matching predictions,
`--qt --ref-first --phenoColList "$trait" --write-samples --print-pheno`
and
`--out "$PANEL/reference-$version/$trait/result"`. Separate prefixes preserve
each `result.log`. Check the version in every log.
Set `ATTEMPT` to the completed Workbench attempt. Repeat the following
comparison for each reference version, setting `version` accordingly.

```bash
version=4.1.3
jq -e '.status == "completed"' "$ATTEMPT/status.json" >/dev/null
ids=()
for trait in LDLC HDLC TG TC; do
  ids+=(--ids "$trait" "$PANEL/reference-$version/$trait/result_${trait}.regenie.ids")
done
python -m tooling.workbench.trait_samples "${selection[@]}" "${predictions[@]}" \
  "${ids[@]}" --ids-with-header --alignment "$ATTEMPT/alignment.json" \
  --out "$PANEL/checked-$version"
for trait in LDLC HDLC TG TC; do
  cmp "$PANEL/masks/$trait.keep" "$PANEL/checked-$version/$trait.keep"
done
```

With `--print-pheno`, the first line of each ID file must contain the trait
name and `NA` separated by a tab. Omit `--ids-with-header` only for a set of
headerless files. Each trait needs a distinct file even if masks coincide.
The helper checks IDs in order and finite selected LOCO values, then compares
chromosome lists, counts and fingerprints with the alignment report. The
runner writes that report before executing the model. Separately verify the
input hashes in `job.json`, including the LOCO hash per trait, and inspect
the actual output manifests.

### Check N for every variant and trait

Use the same physical Step 2 panel, including the same post-conversion BGEN
and Oxford SAMPLE for a [PLINK 2 source](../public/all-of-us-preparation.md#genotype-preparation).
Run this additional check inside the approved workspace from the reviewed
checkout. It requires standard uncompressed single-trait tables with one
additive row per BGEN record. Choose a common eligible site list before
both scans. Use `--minMAC 0.5` for the common-variant comparison and avoid
any further row filters. If either scan skips sites, preserve the failure
and investigate the eligibility rule.

```bash
references=()
for trait in LDLC HDLC TG TC; do
  references+=(--reference "$trait" "$PANEL/reference-$version/$trait/result_${trait}.regenie")
done
bgen_sha256=$(jq -er '.inputs.bgen.sha256' "$ATTEMPT/job.json")
python -m tooling.benchmark.variant_counts "${selection[@]}" \
  --bgen-sha256 "$bgen_sha256" --native "$ATTEMPT/engine" \
  "${references[@]}" "${ids[@]}" --ids-with-header \
  --out "$PANEL/variant-counts-$version"
```

Supply only one engine directory per invocation. The attempt may also
contain a publication copy of the same run. Repeat for the other device
in a new output directory. For LDL-C alone use one trait and its two
reference files. Omit `--ids-with-header` when all lists are headerless.

A pass establishes agreement for [ordered site keys and sample counts](regenie-parity-suite.md#checking-variant-sample-counts).
Continue to check the provenance of the original paired reference
artifacts, native BGEN and LOCO inputs and compare association statistics.
Keep all files, fingerprints and intersections private, including the
summary. Apply the same disclosure review as for LDL-C.

## Conditional extension: type 2 diabetes

Use the published T2D-EHR **case** algorithm (Fig. 1B) and **control** algorithm (Fig. 1C), including survey-based exclusions for controls. Obtain its versioned cohort definitions and code lists from the authors' Workbench resource; pin the export and vocabulary release. A diagnosis code alone does not implement this algorithm. Remove unclassified participants; require canonical 1 = control and 2 = case, inspect counts and covariate/ancestry coverage, and train a separate genome-wide Step 1 with `--bt --cc12`. Prepare and QC the BGEN on the actual T2D-complete cohort. Use the paper matrix binary modes with the T2D predictions and compare both score-only and approximate Firth, including correction counts and failures. This extension awaits the code-list handoff and a cohort with adequate cases; its costs are additional. [T2D definitions](https://pmc.ncbi.nlm.nih.gov/articles/PMC11542015/)

## Cost and disk worksheet

**USD, 1 December 2026, illustrative US on-demand rates.** The table assumes same-location access, one CPU app followed by one L4 GPU app, one real QT matrix and 7 days of retained pilot outputs. These hours bracket a planning scenario; we have no measured Controlled Tier throughput. The CPU preparation allowance includes localization, extracting pilot samples from chr22, and training-panel assembly from accessible sources. Re-price if all-autosome staging, inaccessible indexes, storage locations or available GPU shapes change the workload. Capture the region, machine, attached storage and *actual Workbench app quote* before provisioning. A GPU quote that already includes the VM and disk should replace the corresponding line items. [Workbench cost guide](https://support.researchallofus.org/hc/en-us/articles/360039539411-Getting-Started-and-What-to-Know-About-Costs) · [Available apps](https://support.researchallofus.org/hc/en-us/articles/29767955180436-Overview-of-Applications-in-the-Researcher-Workbench)

| Item | Hypothesis and unit rate | USD |
| --- | --- | ---: |
| EHR extraction | 0.1–1 TiB billed at $6.25/TiB, no free allowance assumed | 0.63–6.25 |
| CPU setup, demo, QC and chr22 selection | 3–10 h at $0.388472/h for n2-standard-8 (8 vCPU, 32 GiB) | 1.17–3.88 |
| Genome-wide training-panel preparation | 6–20 h on the same CPU VM, one shard at a time | 2.33–7.77 |
| Shared official REGENIE Step 1 | 1–4 h on the CPU VM | 0.39–1.55 |
| GPU app setup, rehearsal and three QT cells | 2–6 h at $0.853624/h for g2-standard-8 including one 24 GiB L4, 8 vCPU, 32 GiB host | 1.71–5.12 |
| Provisioned balanced disk | 512 GiB CPU for 24–72 h + 150 GiB GPU for 2–6 h, $0.000136986/GiB-h | 1.72–5.17 |
| Retained bucket data | 10–50 GiB for 7 days at assumed $0.02/GiB-month | 0.05–0.23 |
| Storage operations and incidental charges | Scenario allowance | 1.00–3.00 |
| **Total before reserve** | Calculated with unrounded rates | **8.99–32.99** |
| **Planning envelope** | 25% reserve, rounded up to whole dollars | **12–42** |

Rates: [CPU](https://cloud.google.com/products/compute/pricing/general-purpose) · [GPU VM](https://cloud.google.com/products/compute/pricing/accelerator-optimized) · [disk](https://cloud.google.com/compute/disks-image-pricing) · [BigQuery](https://cloud.google.com/bigquery/pricing) · [storage/transfer](https://cloud.google.com/storage/pricing). An additional 10 CPU hours adds $3.88; an additional 10 L4 VM hours adds $8.54 before storage. Budget alerts notify the researcher; they do not stop compute. [Workbench cost management](https://support.researchallofus.org/hc/en-us/articles/29349492087956-Managing-Your-Researcher-Workbench-Costs)

Read object sizes first. Size CPU workspace disk for the largest simultaneously staged source shard, temporary PLINK copies, retained compact training data, LOCO and headroom. Size the GPU app for the prepared subset, per-attempt localized copies, outputs and JAX caches. If these exceed 512/150 GiB, record the revised disk quote **before** staging. Account for soft-deleted objects, transfer between locations and continued disk charges after pausing. Review the pilot measurements and budget before full chr22, additional repetitions or T2D. Keep IDs, LOCO, SQL results, full GWAS output, logs and manifests inside Workbench. Review proposed aggregates for cells or derivable counts of 1–20 before external release. [Dissemination policy](https://support.researchallofus.org/hc/en-us/articles/22346276580372-Data-and-Statistics-Dissemination-Policy)
