# Floating-Point Policy

| Status | Applies to | Owner |
| --- | --- | --- |
| Active pre-release contract | Rust host arrays and JAX association kernels | Compute maintainers |

Floating-point width is selected by ownership boundary and numerical role. A
single global dtype would either double host bandwidth or weaken Firth solver
stability.

## Contract

1. Phenotypes, covariates and LOCO predictions reach the JAX boundary as
   `f64`. Host dosage and genotype summary buffers remain `f32`. For native
   dosage delivery to Firth, orient high-frequency rows before rounding.
   The original allele-one mean still determines the reported direction.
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

- New host arrays remain `f32` unless a measured host-side algorithm requires
  wider storage.
- New Firth state and objective operands are explicitly converted to
  `jnp.float64`; the documented inner proposal is the only elementwise
  `float32` exception.
- New convergence constants derive from the operand dtype.
- No configuration or manifest field reintroduces `firth_dtype`.
- Output narrowing occurs once during materialization. Inner-proposal products
  widen before every `float64` reduction.
