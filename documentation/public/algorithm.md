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
    dosage["Decode allele-one dosages; mean-impute missing compute values"]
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

For `--qt`, REGENIE Step 1 supplies predictions in standardised residual
units. Each phenotype uses its own ordered sample and covariate basis. The
residual degrees of freedom equal the number of participants minus the rank of
the covariate design, including the intercept.[^quantitative]

For each phenotype and chromosome, convert the LOCO prediction to the units of
the phenotype before subtracting it.

```text
PhenotypeResidual = Residualize(Trait)
Scale = sqrt(sum(PhenotypeResidual²) / residualDegreesOfFreedom)
AdjustedTrait = PhenotypeResidual - Scale × LOCO
ResidualVariance = sum(AdjustedTrait²) / residualDegreesOfFreedom
TraitResidual = Residualize(AdjustedTrait)
```

The numerator uses the projected response because the residual genotype is
orthogonal to the covariates. The null variance uses the **full** adjusted
response. Replacing the latter with its projection can change standard errors
when the prediction has a component in the covariate space.

For each variant, reuse the chromosome state.

```text
GenotypeResidual = Residualize(Genotype)

GenotypeInformation = sum(GenotypeResidual²)

β = dot(GenotypeResidual, TraitResidual) / GenotypeInformation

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
  An initial triangular solve evaluates the fitted values in the original
  covariate columns after centering. A second projection removes remaining
  components in the covariate space. The reductions for the phenotype scale
  and null variance sum the high and low parts of the squared residuals
  separately. The prediction is scaled before the subtraction in a separate
  operation. A phenotype in the covariate span or an exact match between
  standardised residuals and LOCO can leave rounding noise. Values at or
  below the scale-dependent resolution are treated as zero variance.
  Phenotypes, covariates, prediction text and quantitative dosage inputs
  are read at binary64 precision. Quantitative scores and their persisted
  association statistics retain this precision through the output boundary.
  Very large inputs can still magnify rounding differences between devices.
- If allele-one mean dosage is greater than `1`, `g` may shift or flip the internal genotype representation to reduce cancellation. The public `BETA` is restored to `ALLELE1` orientation.
- Quantitative tests calculate shifted genotype sums of squares directly from
  shifted dosages. Reconstructing them from rounded raw moments can lose rare
  allele contributions in large cohorts. Unshifted variants can reuse native
  sums of squares.
- Trait preparation evaluates each response separately with the shared QR
  basis. This keeps reductions independent of other responses in the group.
  Genotype products still use the stacked score matrix.
- The usual genotype sum of squares subtracts the squared projection norm.
  When cancellation threatens accuracy or the variance decision, the QT kernel
  recomputes that row from explicit residuals using the original centred
  design. The kernel splits the covariate and coefficient into high and
  low parts before subtracting the fitted value. This preserves small
  residuals when two nearly equal values cancel. Both paths apply the
  same strict absolute and relative cutoffs. During refinement a constant
  dosage has exactly zero residual variance if the leading covariate is a
  nonzero constant. This prevents QR rounding from making the variant
  testable at very small cutoffs. Without that intercept the kernel
  retains the original design and applies the configured cutoffs.
- On CUDA, changing the number of traits can change the reduction order of
  a matrix product. The projection uses a fixed height of the covariate
  count plus eight rows, and the correction uses eight rows. Larger panels
  use successive products of the same height. Padding affects only the
  score rows and is discarded before reporting statistics. CPU blocks of
  one to seven markers still evaluate one score row at a time.
- The quantitative test evaluates a two-sided normal tail in log space.
  Its asymptotic expansion uses order eight to retain precision for large
  statistics. The binary test keeps its existing order of three.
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

Binary preparation centers and scales nuisance covariates in `float64`, then
uses a QR basis with the intercept preserved. The conditioned design is shared
by the null fit, score projection, and approximate-Firth correction. The null
solver absorbs the mean LOCO offset into the intercept, initializes from the
observed case fraction, fits in `float64`, and safeguards Newton proposals with a finite
likelihood check and step reduction. A small reduced step alone does not
establish convergence; the full Newton correction must satisfy tolerance.
The centered offset representation is retained for score and Firth preparation;
the score kernel's final operands remain `float32`.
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
- Bernoulli variances and information matrices use `[compute].binary_minimum_variance`.
- A score row is invalid when the information is too close to zero under `[compute].binary_relative_variance_tolerance`.
- High-frequency allele-one variants may be internally flipped; successful output is restored to `ALLELE1` orientation.

## Binary approximate Firth fallback

For `--bt --binary-fallback firth_approximate`, every variant first receives the score test. Then `g` chooses correction candidates:

```text
score p-value < pThreshold
```

Because output stores `LOG10P`, this is equivalent to:

```text
LOG10P > -log10(pThreshold)
```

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

The native sparse screen considers variants with observed minor allele
count strictly below 50. The decoder compares the smaller allele sum
against 50 times the BGEN probability denominator before rounding.
Only observed samples contribute to that count. The fraction of nonzero
dosages uses all selected samples, including mean-imputed calls. The
solver rechecks the imputed dosages in minor-allele orientation before
covariate projection. At least
half must be exactly zero, and at least one dosage must exceed the carrier
threshold (default 0.0001). Otherwise the solver uses the full sample.
This distinction matters for probabilistic genotypes. A dosage of 1.8
becomes 0.2 after allele reversal and still counts as nonzero.
The integer MAC check is a preliminary screen. The binary solver uses
the stored float32 mean for orientation. If a mean just above one rounds
to one, the second check can route the variant to the full sample.
This changes the computation path without changing the MAC cutoff.

The solver chooses the pseudo-Firth iteration limit after this second
check. Both compact and masked sparse fits can use half the total
iteration budget, rounded down. Dense fits also apply the configured
pseudo-Firth cap. With the defaults this gives 125 outer iterations for
sparse fits and 50 for dense fits. A slowly converging sparse fit can
therefore finish in the pseudo-Firth phase before trying Newton–Raphson.

For each selected packed8 candidate, the Firth solver chooses the allele
using the same flip mask as the score calculation. It selects the integer
dosage numerator before division by 255 and conversion to `float32`.
This preserves small dosages that would otherwise lose precision when
subtracting a rounded value near two from two. The solver restores the
original effect direction for reporting. In a mixed run this rule applies
to packed rows. Host-decoded dosage rows follow their existing path.

The covariate-only Firth solver accepts a valid initial fit whose modified
score already satisfies the convergence tolerance. This includes balanced,
intercept-only cohorts with zero LOCO offsets; an already converged fit does
not need a further decrease in penalized deviance.

For the Firth correction, G keeps the square roots of the null weights and
the weighted covariate projection matrix in `float64` through genotype
residualization. Rounding these operands early can change the likelihood
ratio when most noncarriers are cases. The score screen retains its original
`float32` operands. G keeps the corrected statistics in `float64` through export.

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

A negative likelihood ratio fails that fit attempt. If every attempt fails,
the row receives a failed correction status.

Successful corrected rows have:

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
QT uses `float64` dosages, imputed means and second moments. Binary
scoring receives `float32` arrays. Output `A1FREQ` and `INFO` use
`float32` in both modes.

| Field | Meaning |
| --- | --- |
| `N` | Observed genotype count after sample alignment. |
| `A1FREQ` | Observed allele-one frequency: mean observed allele-one dosage divided by `2`. |
| `INFO` without `--minINFO` | Observed dosage variance divided by expected Hardy-Weinberg dosage variance, clamped to `[0, 1]`. Missing calls are not counted in the expected denominator. |

With the default dosage calculation, G checks exact equality in the
original integer probability encoding after sample selection and removal
of missing calls. Different probability pairs can give identical dosages.
When every observed dosage is equal and expected variance is positive,
G reports exactly zero. With no observations or zero expected variance,
G writes a null value. Other rows use the existing floating-point moments,
so a zero alone cannot establish that two very close dosages were equal.

### Matching INFO filters on probabilistic genotypes

By default G measures variation in observed dosages. On unphased diploid BGEN,
REGENIE 4.1.3 uses one minus the mean posterior genotype variance divided
by `2p(1-p)`, where `p` is the observed allele frequency. For example, a
certain heterozygote and an equal mixture of the two homozygotes both
give dosage one. Their posterior variances are zero and one respectively.
Consequently, a dosage column alone cannot reproduce the posterior filter.

With [`--minINFO`](cli.md#posterior-info-filtering-on-cpu), G evaluates
posterior INFO in BGEN sample order during dosage decoding. The same
unphased diploid probability block supplies both calculations. For each observed call with probabilities
`p0, p1, p2` the dosage is `d = p1 + 2*p2` and the posterior variance
is `v = p1 + 4*p2 - d*d`. For n observed genotypes, G compares
`1 - sum(v)/(2*n*p*(1-p))` against the inclusive cutoff in binary64.
A monomorphic observed variant receives INFO one. With no observed
calls the variant is excluded. Missing calls never contribute imputed
values to these sums. The filter is independent of other quality controls,
such as minor allele count or the validity of a score statistic.

The joint calculation first sums over the union of aligned sample sets.
G obtains the target sums by subtracting the contributions of participants
outside the target. Both scores must meet the cutoff. The per-phenotype
calculation instead uses only that phenotype's samples throughout. Both
modes report the target's posterior INFO. In a joint scan adding a companion
can remove variants from output even if the target sample is unchanged.

The comparison precedes conversion to the output column's `Float32`
type. A printed or stored score can therefore imply a different decision
on re-filtering. Floating-point evaluation close to a cutoff can depend on
sample order, compression and probability encoding, and the REGENIE build.
For exact checks preserve the source order and compare retained identifiers,
coordinates and ordered alleles. G's diploid model makes no sex-specific
adjustment for non-pseudoautosomal variants.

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

QT and approximate-Firth runs use `float64` for the output fields
`BETA`, `SE`, `CHISQ` and `LOG10P`. Binary score-only runs use `float32`.
In Firth runs G selects candidates from the original single-precision
scores and then widens the four columns before merging corrections.
An uncorrected row retains the precision of its original score test.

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
| `INFO` | Dosage INFO by default, target posterior INFO with `--minINFO`. |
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
