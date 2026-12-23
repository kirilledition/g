# Approximate-Firth CUDA kernel provenance

`firth_components_kernel.cu` is the maintained source for the embedded
`firth_components_kernel.compute_70.ptx` artifact. The frozen files have these
hashes:

- source: `sha256:5ecb0fbf973164c175270b5abf15ef39d2f65ca3031a4a63d74338ee04ec121f`
- PTX: `sha256:fad867293815105b74458013703a64ebe9f19cb72574cf87b0540ad4fcd85896`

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
`fit_compact_pseudo_logistic` kernel uses 50 registers and no barriers.
Neither kernel needs a stack frame or spills registers. Both use one PTX
module per process-long XLA CUDA context. A partially
constructed module is unloaded if symbol lookup fails.

The component kernel evaluates clipped logistic probability, genotype information,
score adjustment, score, and penalized deviance with `f64` accumulation. It
accepts any row-major batch prefix and treats the final input dimension as the
sample dimension. JAX `broadcast_all` batching gives every scalar operand the
same batch prefix, including lane-specific minimum-variance values.

The compact kernel uses one warp per 64-sample lane. Each thread sums two
adjacent contributions before the five shuffle reductions. The FP32 predictor
rounds the product and sum separately. The sigmoid uses `rcp.approx.f32`
to match the JAX 0.11.0 V100 executable. The accumulator, iteration state,
step clipping and stopping tests use FP64. Recheck all seven state fields
with `tests/test_regenie2_binary_cuda_pseudo.py` after changing the compiler,
JAX version or GPU architecture.

The original V100 experiment and its numerical and application gates are
recorded in `documentation/scratchpad/performance.md`. Production validation
must update that ledger after rebuilding this source-owned PTX implementation.
