# Floating-Point Policy

| Status | Applies to | Owner |
| --- | --- | --- |
| Active pre-release contract | Rust host arrays and JAX association kernels | Compute maintainers |

Floating-point width is selected by ownership boundary and numerical role. A
single global dtype would either double host bandwidth or weaken Firth solver
stability.

## Contract

1. Rust preserves quantitative phenotypes, covariates, LOCO predictions,
   decoded dosages and compute moments in `f64`. Packed probabilities
   and exact integer totals can remain encoded until conversion. Binary
   input retains its binary32 semantics.
2. Linear association kernels require JAX x64. Their score operands and four
   association fields use `float64`, including the owned NumPy and Arrow
   arrays. Binary score operands and score-only output use `float32`.
   Genotype frequency and INFO are `float32` for both modes.
3. Retain both the square roots of the Bernoulli weights and the whitened
   genotype projection matrix in `float64` for approximate Firth. Casting
   rounded operands back to double precision cannot recover the weighted
   residuals. The extra storage for these two arrays is `4 * N * T * (C + 1)`
   bytes for N samples, T traits and C covariate columns including the
   intercept. The score-only state does not retain these arrays.
   Null Firth, approximate-Firth outer components, convergence checks,
   likelihood, information, corrected statistics, and fallback Newton-Raphson
   use JAX `float64`.
4. The approximate-Firth inner pseudo-logistic proposal evaluates sigmoid,
   score products, and information products in `float32`, widens products
   before `float64` reductions, and only proposes coefficients for subsequent
   `float64` validation.
5. For approximate-Firth plans, widen all four score fields after selecting
   candidates. Keep the corrected statistics in `float64` through the merge,
   host transfer and Parquet write. Each plan has a single output schema.
6. `firth_dtype` does not exist. Firth width is an algorithm invariant, not a
   user option.
7. Epsilon is derived from the active array dtype with `jnp.finfo(dtype).eps`.
   A float64 epsilon must never be cast down and used as a float32 tolerance.

## Configuration Values

Rust configures finite validated thresholds. Linear variance thresholds
retain the previous `PositiveF32` values when used in binary64 arithmetic.

- positive tolerances and variance floors are greater than zero;
- probabilities are in `(0, 1)` and probability floors in `(0, 0.5)`;
- step-halving scales are in `(0, 1)`;
- sparse carrier dosage thresholds are in `(0, 2]`.

The PyO3 boundary extracts the validated scalar with `.get()` and passes a
Python `float` into the typed JAX configuration. Kernels cast the scalar to the
array dtype at the point of use.

## Review Checklist

- Keep QT inputs and all four association fields in binary64. Verify the
  dtype before and after materialization on full and partial blocks.
- New Firth state and objective operands are explicitly converted to
  `jnp.float64`; the documented inner proposal is the only elementwise
  `float32` exception.
- New convergence constants derive from the operand dtype.
- No configuration or manifest field reintroduces `firth_dtype`.
- Reject a mixed or wrong result dtype in the binding. Inner-proposal
  products widen before every `float64` reduction.
