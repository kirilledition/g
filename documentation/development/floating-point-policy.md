# Floating-Point Policy

| Status | Applies to | Owner |
| --- | --- | --- |
| Active pre-release contract | Rust host arrays and JAX association kernels | Compute maintainers |

Floating-point width is selected by ownership boundary and numerical role. A
single global dtype would either double host bandwidth or weaken Firth solver
stability.

## Contract

1. Phenotypes, covariates and LOCO predictions reach the JAX boundary as
   `f64`. Host-decoded [QT dosage](#quantitative-dosage) uses `f32` or
   `f64` per chunk on CPU and GPU. [BT dosage](#binary-dosage) uses
   `f64` for every host-decoded chunk. Floating-point genotype summaries
   remain `f32`.
2. QT projection and BT score reductions use bounded tiles in `float64`.
   BT retains the score projection, residuals and Bernoulli weights in
   `float64`. Rounding the projection before a precise dot product can
   dominate a nearly collinear genotype's remaining variance.
   QT, BT score and approximate Firth retain CHISQ and LOG10P in
   `float64` through selection, transfer, writing and reading. BETA and
   SE use `float32` at output. QT retains its original `float32` finite-range
   checks for score eligibility.
3. Null Firth, approximate-Firth outer components, convergence checks,
   likelihood, information, corrected statistics, and fallback Newton-Raphson
   use JAX `float64`.
4. The approximate-Firth inner pseudo-logistic proposal evaluates sigmoid,
   score products, and information products in `float32`, widens products
   before `float64` reductions, and only proposes coefficients for subsequent
   `float64` validation.
5. At the Firth merge, narrow BETA and SE once to `float32`. Check all four
   results for finiteness at their output widths. A successful correction
   requires positive SE and nonnegative CHISQ and LOG10P.
6. Firth width is fixed by the algorithm. There is no `firth_dtype` option.
7. Epsilon is derived from the active array dtype with `jnp.finfo(dtype).eps`.
   A float64 epsilon must never be cast down and used as a float32 tolerance.

## Quantitative dosage

For QT with dosage delivery, the engine requests `VariantMajorFormat::LinearScore`.
Rust supplies ALT dosage in `Dosage(Vec<f32>)` when every record uses at
most eight bits per probability. One phased or unphased record with 9–32
bits selects `OrientedDosage64(Vec<f64>)` for the entire chunk. Both
buffers use zero padding. Genotype summaries retain ALT orientation.

In an oriented chunk, a row uses REF dosage when the original `f32` ALT
mean is strictly above one. All other rows use ALT dosage.

- For 9–32-bit records, Rust computes the selected dosage directly from
  integer probability codes and imputes missing values in `f64`. For REF
  rows it uses the same `write_reference_dosages` routine as BT.
- For records with at most eight bits, Rust preserves the usual `f32`
  ALT decoding and imputation. It widens the result before computing
  `2.0_f64 - f64::from(alt)` for REF rows.
- JAX uses the original ALT mean to identify REF rows. With a leading
  intercept, it projects `-REF`, equivalent to `ALT - 2`. Without an
  intercept, it projects `2 - REF`. ALT rows pass through unchanged.

Direct REF decoding avoids losing small differences when subtracting two
from a rounded ALT dosage near two. This can affect a variance decision
near the configured floor. The variance thresholds are unchanged and
floating-point cancellation can still leave a nonzero residual.

Generic `VariantMajorFormat::Dosage` requests still return `f32`. Packed8
delivery has its own representation.

## Binary dosage

Score-only and approximate-Firth runs use the same dosage precision for
the score test. The original `f32` ALT mean determines the orientation.
A value strictly above one selects REF dosage. JAX restores the effect
sign for ALT output.

- For host-decoded dosage on CPU and GPU, the engine requests
  `VariantMajorFormat::BinaryScore64`. Rust forms the selected ALT or
  REF dosage directly from integer probability codes and mean-imputes
  missing values in `f64`. All phased and unphased records from 1 to 32
  bits use `OrientedDosage64(Vec<f64>)` through transfer. This includes
  eight-bit rows in both uniform and mixed-width chunks.
- For packed8, the BT score kernel computes the selected allele's dosage
  numerator within each sample tile. The integer values from 0 to 510
  are exact in `float32`. The kernel widens the numerator to `float64`
  before dividing by 255.
- The correction kernel gathers selected Firth dosages in `float32`.
  The solver follows the precision rules above.

The genotype crate also supports the low-level `BinaryScore` and
`OrientedDosage` requests. Both retain their original `f32` rounding
rules for rows with at most eight bits. `BinaryScore` rounds ALT first.
`OrientedDosage` rounds the selected allele dosage.

## Binary projection and candidate selection

After fitting each logistic null, form the weighted design by scaling
the covariate rows with the square roots of the Bernoulli weights.
A reduced QR factorization in `float64` gives the orthonormal basis `Q`.
The score kernel uses `Q.T * sqrt(weight)` to project dosage tiles.
This projection has no diagonal shift. The null IRLS solve and the
Cholesky transformation of approximate-Firth genotypes retain their
diagonal shift by the configured minimum variance.

Both BT modes require a converged null, variable dosage and residual
variance that passes the configured checks. The score must have finite
BETA and SE in `float32`, positive SE and finite CHISQ and LOG10P in
`float64`. For a valid score, approximate Firth compares the same LOG10P
reported by score-only output with `-log10(p_threshold)` in `float64`.
Only a strictly greater value selects correction. Equality retains the
score. A failed score or correction produces four NaNs with the
corresponding failure code.

## Quantitative projection

QT uses bounded variant tiles for both packed and decoded input. Recompute a
norm from the delivered dosages if its supplied summary has lower precision
than the projection. The ordinary path subtracts the squared projection norm
from the genotype sum of squares. For an identifiable row, compare an error
scale of `N × eps64 × genotype_sum_squares` with
`eps32 × residual_sum_squares`. When the former is larger, evaluate the same
quantity directly by projecting the genotype onto the covariate basis,
subtracting that projection from the genotype and summing the squared
residuals. A tile without such rows skips this second projection. This
selection governs numerical evaluation only. The configured absolute and
relative variance checks are identical on both paths.

## Configuration Values

Rust validates finite thresholds at their configured widths.

| Values | Rust width | Valid range |
| --- | --- | --- |
| `binary.p_threshold` and null-Firth step-halving scale | `f64` | `(0, 1)` |
| Sparse carrier dosage threshold | `f64` | `(0, 2]` |
| Firth and null-Firth tolerances, step limits and fallback step divisor | `f64` | Positive |
| QT and BT variance floors and relative tolerances, null logistic coefficient tolerance | `f32` | Positive |
| Null logistic probability floor | `f32` | `(0, 0.5)` |

The CLI, TOML, run plan and BT execution manifest preserve the same
`f64` candidate threshold. The `float_roundtrip` feature of `serde_json`
keeps adjacent representable values distinct when reopening a manifest.

The PyO3 boundary extracts the validated scalar with `.get()` and passes a
Python `float` into the typed JAX configuration. Kernels cast the scalar to the
array dtype at the point of use.

## Review Checklist

- Check host buffer widths against their numerical role, including chunks
  that mix BGEN probability widths.
- New Firth state and objective operands are explicitly converted to
  `jnp.float64`; the documented inner proposal is the only elementwise
  `float32` exception.
- New convergence constants derive from the operand dtype.
- No configuration or manifest field reintroduces `firth_dtype`.
- Materialization preserves each output type, including for reordered traits
  and the final padded chunk. Test both sides of each significance cutoff
  on stored QT and BT results. Check equality and adjacent `float64` values
  at the Firth cutoff.
- Inner-proposal products widen before every `float64` reduction.
