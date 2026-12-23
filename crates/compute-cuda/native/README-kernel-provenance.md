# Approximate-Firth CUDA kernel provenance

`firth_components_kernel.cu` is the maintained source for the embedded
`firth_components_kernel.compute_70.ptx` artifact. The frozen files have these
hashes:

- source: `sha256:6e787c32e98c56382e73b25b866112dba041e3d6deef4dd22a3da3009e8f0757`
- PTX: `sha256:f4710fefc88c5075e817e3dd59a672d921953806ee3bdbd493b6d736731a4d68`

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
`fit_compact_pseudo_logistic` kernel uses 52 registers and no barriers.
Neither kernel needs a stack frame or spills registers. Both use one PTX
module per process-long XLA CUDA context. A partially
constructed module is unloaded if symbol lookup fails.

The host launches 64 threads for at most 64 sample positions, 128 for up to
128 positions and 256 otherwise. These are complete warps. The final reduction
reads only the partials produced by those warps and supplies zero elsewhere.
Each thread keeps its previous sample assignment for all nonempty inputs.

The component kernel evaluates clipped logistic probability, genotype information,
score adjustment, score, and penalized deviance with `f64` accumulation. It
accepts any row-major batch prefix and treats the final input dimension as the
sample dimension. JAX `broadcast_all` batching gives every scalar operand the
same batch prefix, including lane-specific minimum-variance values.

The compact kernel uses one warp per 64-sample lane. Each thread sums two
adjacent contributions before the five shuffle reductions. The FP32 predictor
rounds the product and sum separately. The sigmoid uses `rcp.approx.f32`
to match the JAX 0.11.0 V100 executable. The accumulator, iteration state,
step clipping and stopping tests use FP64. If the unscaled step magnitude
is strictly below the limit, the clipping scale is one and the quotient is
reused. Equality, unordered comparisons and clipping retain the original
division order. Recheck all seven state fields
with `tests/test_regenie2_binary_cuda_pseudo.py` after changing the compiler,
JAX version or GPU architecture.

The original V100 experiment and its numerical and application gates are
recorded in `documentation/scratchpad/performance.md`. Production validation
must update that ledger after rebuilding this source-owned PTX implementation.
