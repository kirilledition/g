# Floating-Point Policy

| Status | Applies to | Owner |
| --- | --- | --- |
| Active pre-release contract | Rust host arrays and JAX association kernels | Compute maintainers |

Floating-point width is selected by ownership boundary and numerical role. A
single global dtype would either double host bandwidth or weaken Firth solver
stability.

## Contract

1. Phenotypes, covariates and LOCO predictions reach the JAX boundary as
   `f64`. QT dosage buffers use `f32`. Binary dosage buffers use `f32` or
   `f64` according to the [binary dosage policy](#binary-dosage).
   Floating-point genotype summaries remain `f32`.
2. QT projection and BT score reductions use bounded tiles in `float64`.
   BT retains the score projection, residuals and Bernoulli weights in
   `float64`. Rounding the projection before a precise dot product can
   dominate a nearly collinear genotype's remaining variance.
   Persisted association statistics use `float32`.
3. Null Firth, approximate-Firth outer components, convergence checks,
   likelihood, information, corrected statistics, and fallback Newton-Raphson
   use JAX `float64`.
4. The approximate-Firth inner pseudo-logistic proposal evaluates sigmoid,
   score products, and information products in `float32`, widens products
   before `float64` reductions, and only proposes coefficients for subsequent
   `float64` validation.
5. Corrected Firth values are narrowed once when merged into float32 score results.
6. `firth_dtype` does not exist. Firth width is an algorithm invariant, not a
   user option.
7. Epsilon is derived from the active array dtype with `jnp.finfo(dtype).eps`.
   A float64 epsilon must never be cast down and used as a float32 tolerance.

## Binary dosage

In score-only and approximate-Firth runs, one phased or unphased BGEN
record with 9–32 bits per probability selects `OrientedDosage64` for the
entire dosage chunk. Rust and JAX use the same orientation test on the
original `f32` ALT mean. A value strictly above one selects REF dosage.
JAX restores the effect sign for ALT output.

- For 9–32-bit records, Rust forms the selected ALT or REF dosage directly
  from integer probability codes and mean-imputes missing values in `f64`.
  The values stay in `f64` through transfer and score reduction, including
  the score test that screens candidates for approximate Firth.
- For records with at most eight bits, score-only runs round to `f32`
  before flipping. Approximate-Firth runs flip before rounding to `f32`.
  Mixed chunks preserve this order before widening these rows for transfer.
- The correction kernel gathers selected Firth dosages in `float32`.
  The solver follows the precision rules above.

Chunks with at most eight bits per probability keep their `f32` dosage
buffer. QT dosage and packed8 delivery are unchanged.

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

Rust configuration thresholds are finite validated `f64` newtypes:

- positive tolerances and variance floors are greater than zero;
- probabilities are in `(0, 1)` and probability floors in `(0, 0.5)`;
- step-halving scales are in `(0, 1)`;
- sparse carrier dosage thresholds are in `(0, 2]`.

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
- Output narrowing occurs once during materialization. Inner-proposal products
  widen before every `float64` reduction.
