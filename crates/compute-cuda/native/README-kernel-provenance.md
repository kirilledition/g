# Approximate-Firth CUDA kernel provenance

`firth_components_kernel.cu` is the maintained source for the embedded
`firth_components_kernel.compute_70.ptx` artifact. The frozen files have these
hashes:

- source: `sha256:7a638fa5a62baf4c299265269ee804cca14fc781c18f9ccb2d069d4306bd096d`
- PTX: `sha256:fc1af67577847918fe5b095c1853b725bd2be12ad5f7cd277a979c6c865c9a46`

The PTX was generated twice reproducibly with the official
`nvidia-cuda-nvrtc-cu12==12.2.140` wheel using NVRTC options
`--gpu-architecture=compute_70`, `--std=c++17`, and `--fmad=true`. The loaded
`libnvrtc.so.12` has
`sha256:0a18d98e687e24fa33cceb56a0c1d25b4e70a0723bc4e1975a5b78ebb1bf4813`.
The artifact declares PTX ISA 8.2 and target `sm_70`. NVRTC is a generation
tool only and is not a build-time or runtime dependency. Native initialization
requires CUDA driver API version 12.2 or newer and compute capability 7.0 or
newer; unsupported configurations retain the pure-JAX implementation.

CUDA 12.9.86 `ptxas` reports 38 registers, one barrier and 256 bytes of static
shared memory for `compute_firth_components` on `sm_70`. The compact
`solve_compact_pseudo_firth` kernel uses 85 registers and no barriers.
The dense pseudo solver uses 72 registers, the Newton solver 77. Each
uses one barrier resource. No kernel needs a stack frame or spills registers.
All four kernels share one PTX
module per process-long XLA CUDA context. A partially
constructed module is unloaded if symbol lookup fails.

The general component kernel launches 64 threads for at most 64 sample positions, 128 for up to
128 positions and 256 otherwise. These are complete warps. The final reduction
reads only the partials produced by those warps and supplies zero elsewhere.
Each thread keeps its previous sample assignment for all nonempty inputs.

The component kernel evaluates clipped logistic probability, genotype information,
score adjustment, score, and penalized deviance with `f64` accumulation. It
accepts any row-major batch prefix and treats the final input dimension as the
sample dimension. JAX `broadcast_all` batching gives every scalar operand the
same batch prefix, including lane-specific minimum-variance values.

The compact kernel keeps both pseudo-Firth loops on one warp per 64-sample
lane. In the inner pseudo-logistic loop each thread sums two
adjacent contributions before the five shuffle reductions. The FP32 predictor
rounds the product and sum separately. The sigmoid uses `rcp.approx.f32`
to match the JAX 0.11.0 V100 executable. The accumulator, iteration state,
step clipping and stopping tests use FP64. If the unscaled step magnitude
is strictly below the limit, the clipping scale is one and the quotient is
reused. Equality, unordered comparisons and clipping retain the original
division order.

The outer loop recomputes the FP64 Firth components with separate 32-position
partial sums and zero padding to match the general block reduction. The warp
commits beta only when the inner loop succeeds. Dense pseudo-Firth uses a 256-thread block and up to 32 logical warps
for the inner reduction, with one warp per 512 positions. Rows must have
129 through 16,384 samples. Other widths retain the JAX pseudo loop
unless the 64-sample warp solver applies. Newton uses the component
block size and the same per-row FP64 reduction as component evaluation.

The versioned XLA target `g.firth.solver.v1` returns beta, genotype information, penalized
deviance, convergence and failure flags. Recheck all five fields
with `tests/test_regenie2_binary_cuda_pseudo.py` after changing the compiler,
JAX version or GPU architecture.

The original V100 experiment and its numerical and application gates are
recorded in `documentation/scratchpad/performance.md`. Production validation
must update that ledger after rebuilding this source-owned PTX implementation.
