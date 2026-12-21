# Algorithm

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft; public algorithm and result-interpretation reference | main branch as of 2026-07-01 BGEN-backed Step 2 modes | Public interface and compute maintainers |

`g` runs REGENIE-compatible Step 2 single-variant association tests on BGEN input. It does **not** run REGENIE Step 1. Step 2 needs the chromosome-specific leave-one-chromosome-out prediction file produced by Step 1; pass that file with `--pred`.[^regenie-step2]

At a high level, `g` tests one variant at a time:

1. align genotype samples, phenotypes, covariates, and Step 1 LOCO predictions;
2. remove incomplete phenotype/covariate rows;
3. build a reusable null model for each phenotype and chromosome;
4. stream BGEN variants in chunks;
5. compute additive allele-one association statistics;
6. write chunked output plus a manifest that describes the run.

Supported statistical modes:

| Mode | User options | What the row means |
| --- | --- | --- |
| Quantitative | `--qt` | Linear additive effect of `ALLELE1` dosage after covariate and LOCO adjustment. |
| Binary score | `--bt` | Logistic score test for additive `ALLELE1` dosage at the null model. |
| Binary approximate Firth | `--bt --binary-fallback firth_approximate` | Score test for all variants, then approximate Firth correction for variants passing `--pThresh`. |

Unsupported REGENIE behavior should fail clearly. For example, `--bed`, `--pgen`, categorical covariates, `--spa`, and exact Firth are not silently ignored.

> Approximate Firth labels are correction diagnostics. They do not imply exact Firth support.

## Notation used on this page

The main text uses words for data and conventional symbols for scalar statistics.

| Term | Meaning |
| --- | --- |
| `Samples` | Aligned, complete-case samples used for the current phenotype or phenotype group. |
| `Trait` | Quantitative phenotype vector, or binary phenotype vector after REGENIE `1/2` coding is recoded to internal `0/1`. |
| `Covariates` | Complete-case covariate matrix, including the intercept that `g` adds internally. |
| `LOCO` | Chromosome-specific Step 1 prediction. For binary traits this is used as a logistic offset. |
| `Genotype` | Allele-one dosage vector for one variant, with values in `[0, 2]`. |
| `Residualize(value)` | Remove the part of `value` explained by `Covariates`. |
| `WeightedResidualize(value, weights)` | Remove weighted covariate effects under the binary null model. |
| `β` | Reported additive allele-one effect estimate. |
| `SE` | Reported standard error. |
| `χ²` | One-degree-of-freedom chi-squared statistic. |
| `p` | Chi-squared tail probability. |
| `LOG10P` | `-log10(p)`. Larger values mean stronger evidence. |

Public output columns remain uppercase (`BETA`, `SE`, `CHISQ`, `LOG10P`) because those are schema fields.

## Execution flow

```mermaid
flowchart TD
    config["Merge defaults, TOML, and CLI flags"]
    inputs["Open BGEN, sample, phenotype, covariate, and Step 1 prediction inputs"]
    alignment["Align samples and remove incomplete rows"]
    nullModel["Prepare per-phenotype and per-chromosome null state"]
    chunks["Stream BGEN variants in --bsize chunks"]
    dosage["Decode dosages and impute missing compute values"]
    device["Dispatch chunk to JAX CPU or GPU"]
    linear["Quantitative linear test"]
    score["Binary logistic score test"]
    firth["Approximate Firth correction for selected binary candidates"]
    output["Write result chunks, manifest, and effective config"]

    config --> inputs --> alignment --> nullModel --> chunks --> dosage --> device
    device --> linear --> output
    device --> score --> output
    score --> firth --> output
```

Changing the phenotype, covariates, Step 1 predictions, sample file,
multi-phenotype sample mode, trait type, or binary correction plan changes the
statistical analysis, not just runtime behavior.[^regenie-step2]

## Sample and input alignment

For each requested phenotype, `g` builds the analysis sample set by matching rows across:

- the required Oxford `.sample` file paired with the BGEN rows;
- phenotype table;
- optional covariate table;
- Step 1 LOCO predictions.

Matching always uses non-empty, unique `(FID, IID)` pairs; there is no public
IID-only mode. Rows with missing selected phenotype or covariate values are
excluded for that phenotype. Binary phenotypes use REGENIE coding in the input
file (`1 = control`, `2 = case`) and are recoded internally to `0/1`.
The exact missing-value tokens are an empty field, `NA`, `NaN`, `nan`, and
`-9`; every other selected quantitative phenotype or covariate value must
parse to a finite float. Prediction lists must name each phenotype at most
once, and every requested phenotype must resolve to exactly one LOCO file.

This sample set is part of the scientific analysis. Changing it changes `N`, covariate adjustment, LOCO alignment, and all downstream statistics.

## Quantitative Step 2

Upstream REGENIE Step 1 fits quantitative predictions in units of the
covariate-adjusted phenotype's residual standard deviation. Step 2 computes
that scale in the current analysis sample and converts LOCO back to the
phenotype's units. With $n$ participants and $k$ covariate columns (including
the intercept), the calculation for one phenotype and chromosome is:[^quantitative]

```text
TraitResidual = Residualize(Trait)
ResidualDegreesOfFreedom = n - k
TraitScale = sqrt(sum(TraitResidual²) / ResidualDegreesOfFreedom)
AdjustedTrait = TraitResidual - TraitScale × LOCO
ResidualVariance = sum(AdjustedTrait²) / ResidualDegreesOfFreedom
```

The null variance includes the entire adjusted trait, including any component
of LOCO along the covariates. Residualizing each genotype removes those
components from the score numerator.

For each variant:

```text
GenotypeResidual = Residualize(Genotype)

GenotypeInformation = sum(GenotypeResidual²)

β = dot(GenotypeResidual, AdjustedTrait) / GenotypeInformation

SE = sqrt(ResidualVariance / GenotypeInformation)

χ² = (β / SE)²

LOG10P = -log10(Pr[χ² with 1 degree of freedom ≥ observed χ²])
```

The same test can be viewed as the one-degree-of-freedom additive least-squares update after the null model has been removed.[^score-test]

Numerical policy:

- Covariate rank validation uses centered, scaled columns and `float64`
  arithmetic. Large sample counts or a change in a covariate's units should
  not by themselves make a full-rank design invalid.
- Quantitative preparation uses a `float64` QR basis for the covariate span.
  The score uses an explicitly projected offset-adjusted phenotype to limit
  cancellation in the dot product. The null variance uses its full norm
  before that projection.
  Residuals below the scale-dependent `float64` projection resolution are
  treated as zero variance, so roundoff from a trait in the covariate span
  cannot become an association signal.
- With a leading intercept, the projection shifts a genotype when its
  original `float32` mean dosage of `ALLELE1` exceeds one. This preserves
  the effect orientation of `ALLELE1`.
- Quantitative tests calculate shifted genotype sums of squares directly from
  shifted dosages. Reconstructing them from rounded raw moments can lose rare
  allele contributions in large cohorts. Unshifted variants also recompute
  their norm from dosages whenever the native summary has lower precision
  than the projection. When subtracting the projected sum of squares could
  lose a unit of `float32` precision, the kernel uses the squared norm of the
  explicit residual in the same tile. Both paths apply the same validity
  rules to the resulting variance.
- A variant is invalid when residualized genotype variance is too close to zero under `[compute].linear_minimum_variance` and `[compute].linear_relative_variance_tolerance`.
- A phenotype/chromosome state is invalid when the adjusted residual variance is not positive.

## Binary score test

For `--bt`, `g` fits a chromosome-specific logistic null model. The LOCO prediction is a fixed offset in the logistic linear predictor:[^binary]

```text
logit(NullProbability) = Covariates × null effects + LOCO
```

The null coefficients are estimated by iteratively reweighted least squares. The controls are:

- `[compute].binary_null_maximum_iterations`
- `[compute].binary_null_coefficient_tolerance`
- `[compute].null_logistic_nonconvergence_policy`

The `null_logistic_nonconvergence_policy` setting applies to the logistic
null model and, when enabled, the approximate Firth null model. Both fits
are checked before candidate selection, even if no variant needs correction.

- The default `fail` stops the run before writing any rows for the affected
  chromosome and phenotype group.
- With `warn`, a failed logistic fit invalidates every score for that phenotype
  and chromosome. A failed Firth fit invalidates only selected corrections.
  Failed rows have `CORRECTION_STATUS=failed` and NaN statistics. Valid score
  rows and other phenotypes retain their usual results.

For either policy, the affected phenotype's `run_manifest.json` records
`null_model_failures` as a list of distinct `model` (`logistic` or `firth`)
and `chromosome` pairs. The list survives interruption and resume, even if
telemetry is disabled. Binary runs created before this check need a fresh
output directory because the execution plan now includes this policy.

Binary preparation centers and scales nuisance covariates in `float64`, then
uses a QR basis with the intercept preserved. The rank check compares the
singular values of the triangular factor with
`max(samples, columns) × eps64 × largest singular value`. A value at or
below this bound fails the existing rank check.

Nearly dependent columns can amplify QR rounding errors enough to give
different fitted values to samples with identical covariates. For a full-rank
design with at least two nonconstant covariates, preparation refines the basis
when the rank bound exceeds `eps32 × smallest singular value`. Here `eps32`
and `eps64` denote the spacing above one in each floating-point format.
The first triangular factor supplies a change of coordinates. The engine
scales the inputs with powers of two encoded directly in the exponent
bits of `float64`. This avoids rounding the scale factors on GPUs, where
even a one-step error can distort the difference between nearly equal columns.
The engine applies the transformation to the original rows, splitting the
products into high and low parts to preserve small contrasts, then repeats
the QR factorization.
The second triangular factor gives a common transformation for all rows,
so matching rows do not depend on their positions in the factorization.
The refinement keeps all columns, the original rank decision and the same
model. It cannot recover a contrast already lost in the input file.

For a design with an intercept and one predictor, the engine applies the
inverse triangular factor to the standardized rows and keeps the scaled
basis in `float64`. Even a well-conditioned predictor can have small
differences within groups that disappear when the basis is rounded to
`float32`. The other designs retain their `float32` basis. The null fit,
score projection and approximate-Firth correction use the same basis
with a unit intercept. The null solver absorbs the mean LOCO offset into the intercept, initializes from the
observed case fraction, fits in `float64`, and safeguards Newton proposals with a finite
likelihood check and step reduction. A small reduced step alone does not
establish convergence; the full Newton correction must satisfy tolerance.
For a converged intercept-only null with a constant LOCO offset, the fitted
probability is the observed case fraction with the usual probability floors.
Using it directly avoids a logit round trip. Varying offsets retain individual
fitted probabilities.
The centered offset representation is retained for score and Firth preparation.
The score residuals, Bernoulli weights and score projection matrix retain
the null fit's `float64` precision. After fitting, the kernel builds an
orthonormal basis from the covariates scaled by the square roots of the
weights using reduced QR. It subtracts the squared norm of the projected
weighted dosage from the weighted dosage sum of squares. A diagonal shift
in this projection could assign information to a genotype fully explained
by the covariates. The null solver and the approximate Firth genotype
transformation retain their own numerical stabilization.
For the single-predictor design, a nearly cancelling score can require
a second pass over the sample tiles. For a sample count `N` the trigger
is an absolute score at most `2 × N² × eps64` on a variable genotype.
For integer dosages, each product with a binary residual is exact and
has magnitude at most two. The trigger bounds the potential rounding
error from accumulation. When triggered, the engine splits the residuals
into three parts, accumulates their products separately across all tiles
and combines the sums at the end. It uses this result only for the
affected trait and variant when every delivered dosage is 0, 1 or 2.
Rows containing any fractional dosage keep the original dot product.
This procedure preserves small nonzero scores without an absolute
cutoff for the reported effect. The variance calculation and criteria for
validity and Firth selection are unchanged.

Variants with identical dosage in every selected sample are explicitly invalid
for the score test. This includes fractional constant dosages; small projection
roundoff cannot make them eligible for Firth correction.

After fitting the null model:

```text
ScoreResidual = Trait - NullProbability

BernoulliWeight = max(
    NullProbability × (1 - NullProbability),
    minimumVarianceFloor
)
```

For each variant:

```text
WeightedGenotypeResidual =
    WeightedResidualize(Genotype, BernoulliWeight)

Score = dot(Genotype, ScoreResidual)

Information = sum(WeightedGenotypeResidual²)

β_score = Score / Information

SE_score = 1 / sqrt(Information)

χ²_score = Score² / Information

LOG10P = -log10(Pr[χ² with 1 degree of freedom ≥ observed χ²_score])
```

For score-test rows, `BETA` is a score-test effect estimate at the null model. Successful approximate Firth rows report a penalized estimate with the covariate effects held in the offset.

Numerical policy:

- Fitted probabilities are clipped by `[compute].binary_minimum_probability`.
- `[compute].binary_minimum_variance` sets a floor for Bernoulli weights and an absolute threshold for score information.
- A score row is invalid when the information is too close to zero under `[compute].binary_relative_variance_tolerance`.
- High-frequency allele-one variants may be internally flipped; successful output is restored to `ALLELE1` orientation.

## Binary approximate Firth fallback

For `--bt --binary-fallback firth_approximate`, every variant first receives the score test. Then `g` chooses correction candidates:

```text
score p-value < pThreshold
```

A valid row becomes a candidate when the following condition holds in
double precision. Equality stays on the score path.

```text
score LOG10P > -log10(pThreshold)
```

To reproduce the decision, run binary score-only with the same data,
sample selection, device, input representation and compute settings.
Compare the resulting `LOG10P` with the threshold above. A corrected row
contains the new statistic, so its final p-value can lie on either side of
the threshold. A failed correction still counts as a candidate.

Firth correction maximizes a bias-reduced logistic objective:

```text
Firth objective = logistic log-likelihood
                + 1/2 × log(det(information matrix))
```

The determinant term is the Jeffreys-prior penalty used by Firth’s bias-reduction method. It is especially relevant for rare variants, imbalanced case-control traits, and separation-prone logistic models.[^firth]

`g` implements a REGENIE-style approximate Firth path:

1. prepare a covariate-only Firth null model for the chromosome;
2. select variants by score-test p-value;
3. try scalar pseudo-Firth and sparse-carrier paths when applicable;
4. fall back through configured Newton, warm-start, line-search, and step-halving attempts;
5. report the penalized likelihood-ratio statistic for successful corrected rows.

For the carrier-only calculation, observed minor allele count must be below 50.
After mean imputation and orientation to the minor allele, at most half the
selected dosages may be nonzero. This check precedes covariate projection.
The carrier mask then uses a separate dosage threshold (default `1e-4`).
An empty carrier set uses the full likelihood. The compact storage limit
does not change the group included in the likelihood.

The covariate-only Firth solver accepts a valid initial fit whose modified
score already satisfies the convergence tolerance. This includes balanced,
intercept-only cohorts with zero LOCO offsets; an already converged fit does
not need a further decrease in penalized deviance.

The weighted genotype projection uses the square roots of the fitted
Bernoulli variances and the weighted covariate matrix in `float64`.
The projected residuals stay in `float64` when passed to the solver.
Rounding the weights, projection matrix or residuals earlier can change
the likelihood ratio, especially when the fitted probabilities differ
substantially across samples. This increases memory use for candidate
preparation. An older approximate-Firth run needs a fresh output directory
with `resume = false`.

Approximate-Firth outer components, convergence checks, likelihood,
information, corrected statistics, and Newton fallback use `float64`. The
inner pseudo-logistic proposal evaluates its sigmoid, score products, and
information products in `float32`, widens products before `float64`
reductions, and only proposes coefficients for subsequent `float64`
validation.

For corrected rows:

```text
χ²_LRT = 2 × (full Firth objective - null Firth objective)

LOG10P = -log10(Pr[χ² with 1 degree of freedom ≥ observed χ²_LRT])
```

A negative likelihood ratio fails the fit attempt. If no attempt succeeds,
the row is reported as failed. Successful corrected rows have:

```text
CORRECTION_METHOD = firth_approximate
CORRECTION_STATUS = success
```

Failed correction candidates have:

```text
CORRECTION_METHOD = firth_approximate
CORRECTION_STATUS = failed
```

`--firth-se` affects only the reported `SE` for successful Firth rows. It does not change candidate selection, the Firth fit, `BETA`, `CHISQ`, or `LOG10P`.[^firth-se]

## Genotype handling

`g` reads Layout 2 BGEN genotype probabilities from uncompressed, zlib, or
Zstandard blocks and converts them to allele-one dosage.

For unphased diploid biallelic records:

```text
AlleleOneDosage =
    heterozygousProbability
    + 2 × homozygousAlleleOneProbability
```

For packed8-compatible BGEN probability-pair records:

```text
AlleleOneDosage =
    (510 - 2 × homozygousReferenceByte - heterozygousByte) / 255
```

The constants come from BGEN Layout 2 probability storage with 8 bits per stored probability. A stored byte represents `storedByte / (2^8 - 1)`, and the homozygous allele-one probability is inferred as the unstored final genotype probability.[^bgen]

Missing genotype dosages are represented as `NaN` during decode. Before the statistical kernel runs, missing dosages are replaced by the variant’s observed mean dosage among aligned samples. Output `N`, `A1FREQ`, and `INFO` use observed genotype calls, not the imputed compute values.

Native dosage moments remain in `float64` through accumulation, imputation,
and summary-statistic calculation. Packed probability records retain exact
integer moments until this conversion, including GPU-produced summaries.

The dosage representation depends on the statistical model. Both CPU and
GPU use the following rules for host-decoded data.

- **Quantitative traits.** A phased or unphased record with 9–32 bits
  per probability selects `float64` for the whole chunk. Otherwise the
  chunk uses `float32`. In a `float64` chunk, the decoder supplies
  `ALLELE0` dosage when the original `float32` mean dosage of `ALLELE1`
  exceeds one. Other rows retain `ALLELE1` dosage. With a leading
  intercept, the projection negates the `ALLELE0` dosage. This avoids
  subtracting two from a rounded value near two for 9–32-bit records.
  Without an intercept, the projection subtracts the `ALLELE0` dosage
  from two to recover `ALLELE1`. Rows with at most eight bits retain
  their usual `float32` rounding before widening and any allele flip.
  The variance thresholds are unchanged.
- **Binary traits.** When the original `float32` mean dosage of `ALLELE1`
  exceeds one, the test uses `ALLELE0` internally. Both binary modes select
  the allele from the integer probability codes and compute dosages and
  imputation means in `float64` at every width from 1 to 32 bits.

For packed8, the binary score kernel selects the allele from the byte
pair and divides its dosage numerator by 255 in `float64` within each
sample tile. The input stays packed. After screening, approximate Firth
also selects the allele from the probability bytes before dividing by
255. It rounds the resulting candidate dosage to `float32`, just as it
does for native oriented dosage. This avoids subtracting rounded dosages
near two from two. The original flip mask restores the reported effect
direction. Older packed8 Firth runs require a fresh output directory
with `resume = false`.

Reported effects and frequencies refer to `ALLELE1`.

| Field | Meaning |
| --- | --- |
| `N` | Observed genotype count after sample alignment. |
| `A1FREQ` | Observed allele-one frequency: mean observed allele-one dosage divided by `2`. |
| `INFO` | Observed dosage variance divided by expected Hardy-Weinberg dosage variance, clamped to `[0, 1]`. Missing calls are not counted in the expected denominator. |

The INFO calculation checks for constant dosage in the original integer
probability encoding, after selecting participants and excluding missing
calls. Different probability pairs can yield exactly the same dosage.
If all observed dosages are equal and the expected variance is positive,
INFO is exactly zero. No observations or zero expected variance give a
null value. Other rows retain the floating-point moment calculation.
A value of zero alone cannot prove exact equality for very close dosages.

## Multi-phenotype behavior

Multiple phenotypes are requested with repeated `--phenoCol` options.

`[compute] multi_phenotype_sample_mode = "per-phenotype"` is the default. Each phenotype keeps its own complete-case sample set. This matches separate single-phenotype runs, aside from execution optimizations.

`[compute] multi_phenotype_sample_mode = "complete-case"` builds one shared sample-set intersection across all requested phenotypes. This can reuse more work, but it is a different statistical analysis when missingness differs across phenotypes. It changes the sample count, covariate projection, LOCO alignment, and statistics.

## Parameters that can change results

| Option | Why it can change statistics |
| --- | --- |
| `--qt` / `--bt` | Selects the quantitative linear or binary logistic model. |
| Repeated `--phenoCol` | Selects the analyzed trait or traits. |
| Repeated `--covarCol` | Changes covariate adjustment and degrees of freedom. |
| `--pred` | Supplies chromosome-specific Step 1 predictions or offsets. |
| `--sample` | Supplies BGEN row identities and changes sample alignment. |
| `[compute] multi_phenotype_sample_mode` | Changes whether phenotypes use independent or shared complete-case samples. |
| `--binary-fallback firth_approximate` | Replaces selected binary score rows with approximate Firth rows. |
| `--pThresh` | Changes which score-test rows become Firth candidates. |
| `--firth-se` | Changes reported `SE` for successful Firth rows only. |

The QT projection and BT score reductions use `float64` arithmetic on
bounded tiles. Both modes retain `float64` for `CHISQ` and `LOG10P` through
Parquet. The original QT finite-range checks still apply, including the
check for overflow when converted to `float32`. Both modes use `float32`
for effects and standard errors in the [output files](output-files.md#result-schema).
Approximate Firth follows the mixed inner-proposal and `float64` validation
policy above before conversion to the BT output types.

Runtime options such as `--bsize`, `[compute] cpu_threads`, `[compute] device`,
resume, and `[diagnostics] telemetry` should not intentionally change scientific
conclusions. If they change results beyond normal floating-point tolerance,
treat that as a reproducibility bug.

## Trust And Parity Status

The quantitative and binary score-test paths are the primary parity targets.
Binary approximate-Firth support is implemented but remains a pre-release,
parity-sensitive surface. Treat changes to fallback candidate selection,
iteration policy, failure labels, or reported Firth statistics as scientific
behavior changes that require targeted parity review.

Known intentional scope limits:

- REGENIE Step 1 is not implemented.
- Exact Firth is not implemented.
- SPA fallback is not implemented.
- Layout 2 BGEN is the supported genotype source; Zstandard compression uses
  the extension added by BGEN v1.3.

Implementation choices such as chunk size, device, output writer concurrency,
and telemetry mode are operational. They should not change the mathematical
contract, except for ordinary floating-point tolerance.

## Reading output rows

| Field | Interpretation |
| --- | --- |
| `CHROM`, `GENPOS`, `ID` | Variant identity from BGEN metadata. |
| `ALLELE0`, `ALLELE1` | Reported alleles. Effects are for `ALLELE1` dosage. |
| `A1FREQ` | Observed allele-one frequency after sample alignment. |
| `INFO` | Observed dosage INFO score. |
| `N` | Observed genotype count after sample alignment. |
| `BETA` | Additive allele-one effect estimate for the selected mode. |
| `SE` | Standard error for `BETA`. |
| `CHISQ` | One-degree-of-freedom chi-squared statistic. |
| `LOG10P` | Negative base-ten logarithm of the chi-squared tail probability. |
| `CORRECTION_METHOD` | Diagnostic method label: `score` or `firth_approximate`. SPA labels are reserved for future support. |
| `CORRECTION_STATUS` | Diagnostic status label: `success` or `failed`. |

## Operational expectations

- The first chunk shape for a mode may trigger JAX compilation.
- Increasing `--bsize` usually reduces per-chunk overhead but increases memory use and changes JAX compile shapes.
- GPU acceleration depends on enough work per transfer; small scans may be limited by decode, transfer, or output.
- Approximate Firth is slower than score-only testing because candidate variants require iterative correction.
- Resume accepts only manifests whose execution-plan-affecting inputs and settings match the current run.
- Result p-values are not multiple-testing corrected.

## Algorithm appendix: what `Residualize` means

The main text uses `Residualize(value)` for readability. Concretely, if `Covariates` is the complete-case covariate matrix, including the intercept, then:

```text
CovariateProjection =
    Covariates × inverse(transpose(Covariates) × Covariates) × transpose(Covariates)

Residualize(value) =
    value - CovariateProjection × value
```

The quantitative implementation uses a centered, scaled QR basis without
materializing the full sample-by-sample projection matrix. This preserves the
same covariate span with more stable arithmetic.[^implementation-linear]

For the binary score test, `WeightedResidualize(value, weights)` means the analogous covariate removal after multiplying each sample by the square root of its Bernoulli variance under the null model.[^implementation-binary]

## References

[^regenie-step2]: REGENIE documentation, [Overview](https://rgcgithub.github.io/regenie/overview/), “Step 2: Single-variant association testing”; Mbatchou et al., [Nature Genetics 2021](https://www.nature.com/articles/s41588-021-00870-7), Extended Data Fig. 1.

[^quantitative]: REGENIE documentation, [Overview](https://rgcgithub.github.io/regenie/overview/), “Step 2: Single-variant association testing → Quantitative traits”. Implementation: `src/g/compute/regenie2_linear/state.py` and `src/g/compute/regenie2_linear/score.py`.

[^score-test]: Rao (1948), [Large sample tests of statistical hypotheses concerning several parameters with applications to problems of estimation](https://doi.org/10.1017/s0305004100023987), section 3; Mbatchou et al., [Nature Genetics 2021](https://www.nature.com/articles/s41588-021-00870-7), Extended Data Fig. 2 and 3.

[^binary]: REGENIE documentation, [Overview](https://rgcgithub.github.io/regenie/overview/), “Step 2: Single-variant association testing → Binary traits”. Implementation: `src/g/compute/regenie2_binary/state.py`, `src/g/compute/regenie2_binary/score.py`, and `src/g/compute/regenie2_binary/api.py`.

[^firth]: REGENIE documentation, [Overview](https://rgcgithub.github.io/regenie/overview/), “Firth logistic regression”; REGENIE documentation, [Options](https://rgcgithub.github.io/regenie/options/), `--firth`, `--approx`, and `--pThresh`; Firth (1993), [Bias reduction of maximum likelihood estimates](https://doi.org/10.1093/biomet/80.1.27).

[^firth-se]: REGENIE documentation, [Overview](https://rgcgithub.github.io/regenie/overview/), “Firth logistic regression”; REGENIE documentation, [Options](https://rgcgithub.github.io/regenie/options/), `--firth-se`; Wilks (1938), [The large-sample distribution of the likelihood ratio for testing composite hypotheses](https://doi.org/10.1214/aoms/1177732360).

[^bgen]: BGEN Working Group, [BGEN v1.2 specification](https://www.chg.ox.ac.uk/~gav/bgen_format/spec/v1.2.html), “Genotype data block (Layout 2)”, “Probability data storage”, and “Representation of probabilities”. Implementation: `crates/genotype/src/bgen/decode/mod.rs` and `crates/genotype/src/preprocess.rs`.

[^implementation-linear]: Implementation: `src/g/compute/regenie2_linear/state.py` builds the orthonormal covariate projection state; `src/g/compute/regenie2_linear/score.py` applies it to variant chunks.

[^implementation-binary]: Implementation: `src/g/compute/regenie2_binary/state.py` builds the weighted null-model score state; `src/g/compute/regenie2_binary/score.py` computes score, information, `BETA`, `SE`, `CHISQ`, and `LOG10P`.
