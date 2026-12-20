# Step 2 study protocol

This is the development and pilot protocol. The final analysis requires a
separate, dated freeze of the release commit, execution environment, held-out
sample, run budget and independent reviewers. A passing pilot alone does not
authorize any claim of speed, calibration or general equivalence.

## Question and scope

Can one GPU reduce end-to-end time for a multi-phenotype REGENIE Step 2 scan
while preserving variant-level statistical decisions? The initial target is a
shared scan of four quantitative traits on autosomal, diploid, biallelic BGEN
Layout 2, with distinct LOCO offsets and three sample masks. Report binary
score and approximate Firth as separate analyses. Keep the single-trait and
common-sample comparisons as controls. Evaluate the initial target even if
another mode proves faster. Exclude Step 1 timing, interaction, set-based,
sex chromosome, SPA and exact-Firth claims.

Use official REGENIE 4.1.3 as the primary reference and 4.1 as the historical
check. Record both executable hashes and every command. Run both versions on
the same BGEN and aligned inputs. Record the prediction producer separately
from the Step 2 executable. A reference disagreement stays visible and cannot
be resolved by selecting the closer reference after observing the results.

## Statistical checks before timing

1. Independently match ordered FID/IID to the source export. Save the ordered
   sample hash, per-trait inclusion counts, case counts, missingness and
   exclusions. Retain BGEN, sample, phenotype, covariate and LOCO hashes, Step 1
   command, binary hash and prediction-list mapping. Check for chromosome and
   trait variation in LOCO. Zero predictions qualify only as a control.
2. Compare per-trait inclusion with separate runs on exactly those samples.
   Repeat with the common intersection. Reverse trait and group order and
   change the batch width. Use the supplied allele-one convention consistently
   and report effects per copy of that allele. Encode controls as 1 and cases
   as 2. For the primary comparison, omit `--firth-se` in both programs and
   use the same 0.05 candidate threshold. Evaluate `--firth-se` separately
   with the option enabled in both programs.
3. Match by phenotype, CHROM, GENPOS, ID, ALLELE0 and ALLELE1. Report
   multiplicity, unmatched keys, N, signs including zero, status, candidate
   selection, correction method, omissions and nonfinite values. Compare
   against the paired uncorrected reference for membership. Do not silently
   assign a candidate when printed precision straddles the cutoff.
4. Require every existing [strict per-row bound](regenie-parity-suite.md),
   with no unexplained key, sign, status or decision disagreements at 0.05
   and 5 × 10⁻⁸. Include all failed rows in the denominator. Report INFO
   separately because observed-dosage and imputation-quality measures differ.
   For filtering, use a [common precomputed variant list](regenie-parity-suite.md#freezing-a-common-variant-panel).
   Report sites lost to selection separately from changes in decisions on
   shared sites. Present medians, p99,
   maxima and discrepancy counts for each model and platform.
5. For deliberate failures use independent mathematical expectations. For
   N = 98,304 the collinear variants must fail and the valid QT and BT
   controls must have absolute chi-square error below 0.015 from 98,302 and
   below 0.02 from 98,304, respectively. Keep this suite separate from the
   regular all-valid comparison. Show the 8-, 16- and 32-bit allele reversals
   separately from frequency estimates on an unselected sample.

## Experiment order

| Series | Runs and stop conditions |
| --- | --- |
| E0 | Reproduce the small controls, public 500 × 500 example and chr22 on CPU and GPU. Trace a separate run to verify actual kernels. |
| E1 | Compare four distinct traits per type with three masks, genotype and table missingness, distinct LOCO and single-trait controls. Scale to 1, 8 and 32 traits only after the small checks pass. |
| E2 | Pilot N of 2,504, 10,000, 50,000 and 100,000 starting with 10,000 variants. Try widths 128, 400, 512 and 1,024 within memory limits. Attempt N of 250,000 and full chromosomes only if smaller jobs complete. |
| E3 | Vary one factor at a time across mask overlap, genotype precision, compression, missingness, MAC and Firth load. Report fallback and failures alongside completed runs. |
| E4 | Repeat on independent multichromosome inputs with informative Step 1 predictions. Require documented access and independent review before using any restricted analysis. |
| E5 | Start with 100 independently seeded null and alternative replicates per chosen scenario. Use separate pilot and evaluation seeds. Report failure rates, QQ plots, bias, power and uncertainty by replicate. Freeze final replicate counts before evaluation. A small pilot cannot establish calibration at 5 × 10⁻⁸. |
| E6 | Profile and disable each optimization separately. Retain it only after the same correctness checks and a matched resource comparison. |

## Time and resource budget

Run A (official REGENIE), B (g CPU) and C (g GPU) under the same external CPU
affinity limit on the same node. Record NUMA placement, thread limits, device,
file system, output format, hardware and software versions. Use identical
work, including native batched reference scans where sample semantics allow.
Keep any tuning input separate. For the pilot shuffle ABC, ACB, BAC, BCA, CAB
and CBA using seed 213. One pass through these orders defines one block.
Choose and freeze the number of independent blocks before the held-out run.

Measure from process launch until successful exit after flushing all output.
Include imports, JIT, reading, synchronization and writing. Measure preparation,
Step 1, verification and conversion to a common downstream form separately.
Label empty and warm compilation caches separately and report uncontrolled
file caching. Keep profiler runs, warmups, empty resumes and partial runs out
of speed estimates. Show all unsuccessful attempts and invalidate incomplete
paired blocks. Record time to first result, CPU seconds, peak RSS, peak device
memory, bytes written and validated variant–trait pairs per second.

Publish raw paired times and the median paired ratio of reference time to g
time with a 95% interval resampling independent blocks. Show individual points
when few blocks exist. Require the lower bound to exceed one on the frozen
primary workload before claiming acceleration. Report slowdowns and the
crossover range. If no advantage is supported, evaluate a reproducible
validation suite and its measured relevance as a separate contribution.

## Pilot amendment for heterogeneous sample sets

The development pilot found a difference between simultaneous and separate
official QT scans. Record this as a post-pilot decision. On the modified open
example, four traits with three masks produced 173 of 2,000 rows outside at
least one comparison criterion, including four sign changes. Using the original
genotypes retained 170 discrepancies. Two traits with the same mask agreed on
all 1,000 rows. Repeating with both official versions retained the difference.
Neither significance threshold changed. This is evidence about these inputs,
not an estimate of disagreement in other cohorts.

For per-phenotype correctness retain the separate reference scans on the
identical participants. For performance also measure a reference grouped by
identical masks, checking each group against its single-trait controls. Record
the total time for all groups including startup, with the same aggregate CPU
budget. Report ungrouped upstream batches separately. Exclude any batch that
fails the matched comparison from speed ratios. Keep the common-sample run as
a distinct control. Do not substitute its timing for the three-mask target.

## Checks added after the pilot

- Check the CPU affinity of helper threads during each arm. A startup check
  on the main process missed XLA threads with a wider allowed CPU set on a
  Linux GPU node. Retain that attempt in the run inventory. Repeat the full
  comparison under the same enforced affinity for all arms.
- Retain the original chromosome labels and a count of unmatched keys.
  Document any changes to the input separately. See
  [comparisons across tools](../public/output-files.md#comparing-results-across-tools).
- Compare allele reversal within one encoding. For a precision experiment,
  freeze the list of variants before association testing, then record the
  effect of exporting the same dosages at each bit depth. Report candidate
  transitions and final decisions separately for each program.

## Release and review record

The maintainer records the candidate SHA, lockfile and binary hashes, build
log, exact commands, raw run inventory and verification reports. A statistical
reviewer checks the independent expectations and exclusions. A second
researcher must reproduce the open analysis from a clean installation.
Before submission record named responsibilities, data approvals, license,
attribution, archive contents, AI assistance and support contact. Never put
participant-level data, credentials or private paths in the public archive.
