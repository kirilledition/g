# Step 2 results on the public REGENIE example

On 1 December 2026, the quantitative, binary score and binary approximate-Firth CPU comparisons all passed the [prespecified checks](regenie-parity-suite.md#agreement-in-the-paper-benchmark). The public upstream simulation has 500 people, 500 variants across chromosomes 1–3 and three covariates. The binary trait has 121 cases and 379 controls. All 500 samples had complete genotypes at the tested variants, and the smallest observed MAC was 13. Both implementations received the same upstream Step 1 predictions for each phenotype.

| Step 2 mode | Official REGENIE CPU (s) | g CPU (s) | CPU agreement | g GPU |
| --- | ---: | ---: | --- | --- |
| Quantitative | 0.012 | 1.556 | Passed | Not run |
| Binary score | 0.013 | 2.274 | Passed | Not run |
| Binary approximate Firth | 0.014 | 6.783 | Passed | Not run |

One fresh process per cell, two threads, Intel Xeon Platinum 8573C, Linux x86-64, JAX and jaxlib 0.11.0. Timings include startup and writing results. Every native cell had an empty JAX cache, and the OS file cache was uncontrolled. These observations establish agreement on this example. A throughput benchmark requires a larger cohort and repeated runs.

## Accuracy

All 500 keys, their multiplicities, effect alleles and sample counts matched in each mode. There were zero sign disagreements and zero crossings at either p < 0.05 or p < 5 × 10⁻⁸. Both implementations recorded 25 Firth corrections and zero failures at the shared 0.05 threshold, using the default upstream SE convention. The table gives absolute differences between the two CPU implementations. LOG10P denotes −log₁₀(p).

| Model | Implementation | Statistic | Median absolute error | 99th percentile | Maximum |
| --- | --- | --- | ---: | ---: | ---: |
| qt | g_cpu | A1FREQ | 1.52588e-08 | 2.95639e-08 | 2.95639e-08 |
| qt | g_cpu | BETA | 2.12426e-08 | 3.41652e-07 | 4.64984e-07 |
| qt | g_cpu | SE | 2.59629e-08 | 1.08116e-07 | 4.73552e-07 |
| qt | g_cpu | CHISQ | 3.19206e-07 | 5.3411e-06 | 6.08582e-06 |
| qt | g_cpu | LOG10P | 2.07142e-07 | 4.62569e-06 | 5.30663e-06 |
| bt_score | g_cpu | A1FREQ | 1.52588e-08 | 2.95639e-08 | 2.95639e-08 |
| bt_score | g_cpu | BETA | 1.26749e-07 | 5.38359e-07 | 3.79314e-06 |
| bt_score | g_cpu | SE | 2.37313e-07 | 5.06773e-07 | 5.28522e-07 |
| bt_score | g_cpu | CHISQ | 2.91842e-07 | 4.94201e-06 | 5.38475e-06 |
| bt_score | g_cpu | LOG10P | 1.99313e-07 | 4.07657e-06 | 4.74174e-06 |
| bt_firth | g_cpu | A1FREQ | 1.52588e-08 | 2.95639e-08 | 2.95639e-08 |
| bt_firth | g_cpu | BETA | 1.26749e-07 | 5.38359e-07 | 3.79314e-06 |
| bt_firth | g_cpu | SE | 2.37313e-07 | 5.06773e-07 | 5.28522e-07 |
| bt_firth | g_cpu | CHISQ | 2.89322e-07 | 4.94982e-06 | 5.38475e-06 |
| bt_firth | g_cpu | LOG10P | 1.99313e-07 | 4.551e-06 | 4.79221e-06 |

The [first run](https://github.com/kirilledition/g/actions/runs/46613016510/job/142522780370) found 13 sign disagreements and three nominal-threshold crossings for the quantitative trait. The [investigation](regenie-parity-suite.md#quantitative-discrepancy-found-by-the-public-example) identified the LOCO scale and the null variance calculation. The field `INFO` has a [separate compatibility limitation](../public/compatibility.md). Upstream emitted 1 at all 500 sites. Native `INFO` ranged from 0.895004 to 1 and differed by more than 10⁻⁶ at 262 sites.

## Reproduce this measurement

```bash
git clone --branch paper/step2-open-matrix https://github.com/kirilledition/g.git
cd g
git checkout 8b60785ea8f16c84d25c6f091b9a5419d6d58ae9
just paper-open results/open-cpu --threads 2 --skip-gpu
cat results/open-cpu/matrix/report.md
```

Use a fresh output directory. On a prepared NVIDIA node run `just paper-open results/open-gpu --threads 2`. The [Linux CI log](https://github.com/kirilledition/g/actions/runs/46617071342/job/142536847712) records the GitHub test-merge SHA `23ac9b3fc01666211dc6f5d21306cf52420aed79` for the PR commit above. The [CI artifact](https://github.com/kirilledition/g/actions/runs/46617071342/artifacts/15470824909) contains the full report, commands, inputs, logs and per-cell outputs during its retention period.

| Software | Version | SHA-256 |
| --- | --- | --- |
| Official REGENIE Linux executable | v4.1.gz | `7cae6c98b8b76f786a423094c0fdf438f9b5f0446b8504714cc76cd1089f7364` |
| g native extension | 0.1.0 | `3eb98baac5a192d20206bdfa3791e1d9643d8cf2bbcfb41ac37f0cce8bebd8fb` |
