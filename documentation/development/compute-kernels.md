# Compute Kernels

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft; development contract | JAX association kernels and target bridge as of 2026-07-10 | Compute maintainers |

JAX kernels own statistical computation after native I/O has aligned samples and
decoded genotype chunks. Public mathematical behavior is documented in
[Algorithm](../public/algorithm.md).

## Source Map

| Path | Responsibility |
| --- | --- |
| `src/g/compute/common/` | Shared dtype, genotype, linear algebra, and p-value helpers. |
| `src/g/compute/regenie2_linear/` | Quantitative Step 2 state preparation and score/statistic kernels. |
| `src/g/compute/regenie2_binary/` | Binary null model, score test, candidate selection, correction, diagnostics, and Firth paths. |
| `src/g/jax_backend.py` | Coarse group/chromosome/compute/materialize adapter called by Rust. |
| `crates/engine/src/` | Rust owner of aligned inputs, batching, scheduling, and host-result writing. |
| `crates/compute-cuda/` | Optional typed-XLA FFI CUDA reductions used by compatible GPU kernels. |

## Kernel Boundary

Kernels should receive:

- aligned phenotype/covariate/prediction state;
- variant-major genotype dosage chunks or packed GPU-compatible genotype data;
- immutable numerical configuration;
- typed device policy. Score/Firth widths and matmul precision are fixed
  kernel/runtime invariants.

Kernels should not:

- read CLI/TOML/environment directly;
- parse BGEN, phenotype, covariate, or prediction files;
- write output files;
- introduce hidden constants that affect public statistics or compiled shapes.

Association kernels receive one mean per variant from genotype delivery.
The quantitative path also requires the sum of squared imputed dosages.
For shifted alleles it recomputes the squares after subtraction to avoid
cancellation. Approximate Firth requires an explicit sparse-candidate mask.
An all-false mask requests dense correction. The solver only receives
`BinaryChunkConfig`, keeping chromosome-only null settings out of the JIT key.

Direct kernel tests supply these same inputs and check results against
independent references. The packed8 binary score determines allele orientation
from the supplied means before decoding the probability pairs.
Approximate Firth applies the same orientation to the integer numerators
of the selected rows before rounding the candidate dosages to float32.
It retains the flip mask for the reported effect direction.

### Repeated packed8 rows

Quantitative scans can score repeated compressed members once.
For a scheduled block of 16,384 variants the producer checks
that slot 13,312 is unused and that every logical reference fits in slots
0 through 13,311. This requires at least 3,072 repeated members (18.75%).
The check uses host metadata before upload. The Rust scheduler compares
the compressed bytes before sharing a slot.

A single JAX program decodes and scores a fixed width of 13,312, then
gathers the results and exact integer sums in variant order. CUDA checks
each logical checksum separately. The score uses the existing precision
and numerical thresholds. The extra executable may
increase compilation time on the first scan. The threshold was evaluated
on 1KG data with 2,504 samples on a 16 GiB V100. Its benefit can vary
with GPU, sample count and the distribution of repeats.

Partial blocks, less repetitive schedules, shared genotype sources
and blocks retained for reuse keep the ordinary layout. If the resident
cache cannot admit a block, the ordinary quantitative path can still
use the compact layout when the schedule qualifies.

Binary score and approximate Firth always keep the logical width.
Keep the separate decode and score compilation boundaries for binary
score as well. On a stress panel of nearly constant dosages, narrowing
the score changed the failure status of 245 of 16,384 rows. Combining
decode and score at full width changed 56. Both changes violate the
requirement to preserve decisions even if the significance calls agree.

## Quantitative Contract

Quantitative kernels implement REGENIE Step 2 linear association:

- covariate projection/residualization;
- LOCO-adjusted phenotype residuals;
- additive allele-one dosage effect;
- one-degree-of-freedom chi-squared statistic and `LOG10P`;
- numerical masks for low residualized genotype variance.

Changing this path requires parity tests and public algorithm updates when
statistics or accepted failure conditions change.

## Binary Contract

Binary kernels implement:

- chromosome-specific logistic null fitting with LOCO offset;
- binary score statistic;
- optional scalar approximate-Firth candidate selection and correction;
- Firth and null-Firth solver diagnostics;
- correction method and status labels for successful and failed rows.

Changing binary correction behavior requires tests for score-only, approximate
Firth, diagnostics, failure-code mapping, and public documentation updates when
user-visible statistics or tuning semantics change.

### Candidate selection and dispatch

One device reduction computes the full Firth candidate count before the
capacity limit. The fixed-capacity plan keeps flat indices and an activity
mask. Padded slots stay inactive even on overflow. The solver uses the same
count that the host receives for its capacity check. The immutable chunk
policy excludes settings used only for fitting the null model.

Active candidates precede padding, including after optional grouping.
The split uses a single inclusive prefix sum of the compact mask.
For an active compact lane its position in the compact stream is the prefix
minus one. For an active dense lane its position in the dense stream is the
original zero-based lane index minus the prefix. These positions also read
the results back in candidate order before the final merge into the
association arrays. Inactive lanes get the empty result. The compact limit
remains 64 carriers. Variants above that limit retain their carrier mask in
dense storage.

With CUDA components and capacity for exactly two batches, one dispatch
selects the unsplit, general split or paired path. If the dense and compact
streams each contain between one and a full batch of candidates, the paired
path builds one fixed-size batch per stream. Both solvers can start without
further host reads to test stream occupancy. Lane ranks still refer to the
original plan, including when the last active lane falls in the second half.

The general split checks for dense candidates before starting the dense
solver. The unsplit branch checks for an empty candidate set. In a two-batch
stream the second batch runs only if its first lane is active. Larger plans
use a bounded loop with a per-batch guard. Neither dispatch nor padding
changes the reported count, the overflow check or the 64-carrier limit.

For compressed input, only the Firth finalizer accumulates the two counts
used to decide sparse eligibility. The linear and binary score-only kernels
retain the exact moments and the same row validation. See the
[private target contracts](binding-layer-policy.md) for the buffer layouts.

## Numerical Configuration

Numerical thresholds and iteration policies are canonical TOML options and must
be threaded from `crates/interface/src/config.default.toml` through the Rust
`RunPlan` and typed JAX backend config into kernel config dataclasses.

Examples:

- linear variance floors;
- binary probability and variance floors;
- null logistic nonconvergence policy;
- Firth iteration, tolerance, and line-search limits.

Linear score arithmetic uses `float64`. The runtime matmul precision
setting for single-precision operands does not narrow binary64 arrays.
Binary scores use `float32`. Approximate-Firth outer components, reductions,
solver state, convergence, likelihood, corrected statistics, and Newton
fallback use `float64`; only the inner pseudo-logistic elementwise proposal
uses `float32` before widening its products for `float64` reductions. JAX x64
is enabled, and JAX matmul precision is `float32`. These are fixed
implementation policies, not configuration fields. Do not add module-level
runtime constants for configurable numerical behavior or expose fixed
width/runtime policy as configuration.

## JAX Runtime

JAX runtime policy is configured before backend initialization. Code that imports
JAX-heavy modules should stay behind explicit runtime boundaries when needed to
preserve device/cache setup order.

The native typed-XLA handlers are compiled against the vendored headers from
`jaxlib==0.11.1`. Production therefore supports exactly `jax==0.11.1` and
`jaxlib==0.11.1`. The project metadata pins JAX directly; JAX 0.11.1's own
package metadata constrains jaxlib to that exact release. Backend construction
checks both observed versions before any project-owned FFI target is registered,
so a manually drifted `--no-sync` environment fails instead of crossing an
unqualified native ABI boundary.

The JAX 0.11.1 wheel supplies XLA FFI 0.4. The CUDA translation units
check the interface version, and both build scripts verify the vendored
header hashes. To update the runtime, check the CPU suite and run
`just test-gpu-local` with a freshly built native module. The latter compares
all five Firth solver outputs against JAX, including stopping decisions.

Keep the JAX and jaxlib pair at 0.11.1 until a newer pair passes both
the CUDA stopping-decision checks and the CPU and GPU chr22 approximate-Firth
benchmark. On a Ryzen 7 9800X3D with an RTX 4080 SUPER, the 0.12.2 pair
increased hot scan time on both devices. Its GPU sigmoid also changed FP32
rounding at the convergence boundary. See the
[JAX release notes](https://github.com/jax-ml/jax/blob/jax-v0.12.2/CHANGELOG.md).

GPU approximate Firth uses a private CUDA component reduction when the Linux
CUDA driver reports API 12.2 or newer and the selected device has compute
capability 7.0 or newer. The checked-in compute-70 PTX is loaded lazily into
the XLA execution context. Component evaluation preserves the established
`float64` reductions, probability clipping and validity rules. For up to
64 or 128 sample positions it launches 64 or 128 threads respectively.
Larger inputs retain 256 threads. Missing warp partials contribute zeros.

For lanes with exactly 64 sample positions, one CUDA warp executes both
pseudo-Firth loops in a single launch per batch. Each inner iteration sums
adjacent pairs of samples. Separate FP32 multiply and add instructions, the
reciprocal instruction and FP64 accumulation match the JAX 0.11.0 reduction
on V100. A step strictly within the limit reuses the original FP64 quotient.
Clipped steps, ties and NaNs keep the original division order. Each outer
iteration reduces two 32-sample halves separately, preserving the FP64
component tree. The warp handles rollback, iteration limits and the
slow-convergence check on iteration 15.

Dense rows with 129 through 16,384 samples run both pseudo-Firth loops
within one 256-thread CUDA block per candidate. The inner computation
packs four, two or one consecutive samples according to row alignment.
It assigns one logical warp per 512 positions, using up to 32 warps to
reproduce the JAX 0.11.0 V100 reduction tree. The outer computation uses
the original FP64 block reduction. Other widths outside these two cases
keep the JAX pseudo-Firth loops.

JAX retains initialization, terminal statistics and selection of candidates
for Newton fallback. When the native Newton solver is available, JAX
passes the fallback mask into the solver's initial validity flags on the
device. This avoids a host check even when no lane needs Newton. CUDA
blocks for inactive lanes skip the iterations, and the merge keeps every
successful pseudo-Firth result. The JAX fallback still checks whether any
lane needs Newton before starting its loops. A failed search
leaves the previous state intact. The compact path divides by its dynamic
step limit, while the dense path multiplies by the reciprocal of the
constant limit. For a dense cohort of exactly 64 samples the Newton loop
stays in JAX to preserve this distinction. The carrier mask and inactive
lanes keep the same semantics across both implementations.

On this CUDA path, plans of up to two batches keep candidates in selection
order. This skips the heuristic classification and permutation of padded
genotypes before splitting dense and compact lanes. Larger plans retain
grouping to limit the spread of difficult dense cases across batches.
Both paths scatter results to the same trait and variant positions.
CPU and unsupported GPU environments retain the JAX implementation and
original grouping policy.
Failure after a successful capability proof, such as a driver rejecting the
validated PTX during execution, is a runtime error rather than an in-flight
solver switch; falling back after an executable starts would mix implementations.

Profile mode may intentionally synchronize device work for timing. Production
progress logging must not add synchronization only for observability.

## Testing

Relevant tests include:

- `tests/test_regenie2_linear.py`;
- `tests/test_regenie2_binary.py`;
- `tests/test_regenie2_binary_firth_null.py`;
- `tests/test_regenie2_binary_scalar_firth.py`;
- `tests/test_regenie2_binary_cuda_pseudo.py`;
- `tests/test_regenie2_parity.py`;
- `tests/parity/`.

Use [Testing and Parity](testing-and-parity.md) for validation tier selection.
