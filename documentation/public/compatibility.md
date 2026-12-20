# Compatibility

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | main branch as of 2026-07-20 REGENIE Step 2 compatibility | Public user docs |

This page is the canonical public compatibility and scope reference.

`g` is pre-release. Backward compatibility is not guaranteed until a stable
release line exists.

## Supported Surface

| Area | Status |
| --- | --- |
| REGENIE Step 2 quantitative traits | Supported with `--qt`. |
| REGENIE Step 2 binary score test | Supported with `--bt` and guarded by a full-chromosome upstream parity gate. |
| Binary approximate Firth fallback | Supported with `--bt --binary-fallback firth_approximate` and guarded by a full-chromosome upstream parity gate. |
| Layout 2 BGEN input | Supported with uncompressed or zlib blocks and the BGEN v1.3 Zstandard extension. |
| Oxford `.sample` files | Required for BGEN row identities. |
| Embedded BGEN sample identifiers | The reader checks the block structure and count. Supply row identities with `--sample`. |
| Sample identity | Fixed to non-empty, unique `(FID, IID)` pairs across aligned inputs; IID-only matching is unsupported. |
| Multiple phenotypes | Supported with per-phenotype semantics by default. |
| Output | Chunked Parquet datasets under each phenotype run's `parts/` directory. |
| GPU execution | Supported through JAX when the environment exposes a compatible accelerator. |
| TOML config | Supported through `--config`. |

## BGEN input checks

Use the Oxford `.sample` file from the same export, in BGEN sample order.
The [BGEN specification](https://www.chg.ox.ac.uk/~gav/bgen_format/spec/latest.html)
allows one arbitrary byte string per sample. The reader does not compare those
strings with Oxford `(ID_1, ID_2)` pairs. Permuting rows in a valid `.sample`
file can therefore assign genotypes to the wrong people without a count error.

The reader rejects reserved header flags and offsets that overlap the header
or embedded sample block. Padding before the first variant is allowed. The
declared variant records must end exactly at the end of the file. For zero
variants the offset must point to the end of the file.

## Not Implemented

| Area | Behavior |
| --- | --- |
| REGENIE Step 1 | Not implemented. Use upstream `regenie` and pass `--pred`. |
| PLINK BED input | `--bed` is outside the current option surface and fails as unknown. |
| PLINK2 PGEN input | `--pgen` is outside the current option surface and fails as unknown. |
| Sample/variant filters | `--keep`, `--remove`, `--extract`, and `--exclude` fail as unknown. |
| Categorical covariates | `--catCovarList` fails as unknown. |
| SPA fallback | `--spa` fails as unknown. |
| Exact Firth | No option is exposed; unsupported flags fail as unknown. |
| Alternative tests and time-to-event traits | `--test` and `--t2e` fail as unknown. |

Unsupported flags fail loudly so REGENIE command migration does not silently
drop scientific intent.

## Future Goals

| Area | Goal |
| --- | --- |
| Python embedding API | Expose a supported Python API after the CLI, configuration, output, and runtime contracts stabilize. |

## REGENIE Command Migration

The supported command is intentionally close to REGENIE Step 2:

```bash
g regenie --qt --bgen ... --sample ... --phenoFile ... --phenoCol ... --pred ... --out ...
```

Important migration limits:

- Replace Step 1 commands with upstream `regenie`, not `g`.
- Keep BGEN Step 2 inputs; BED/PGEN Step 2 inputs are not accepted.
- Compare equivalent statistical modes only. A binary score-only `g` run should
  not be compared to upstream REGENIE output that used approximate Firth.
- Use the matching blocking upstream parity mode when changing score-only or
  approximate-Firth statistics; neither binary mode is validated by comparing
  it with the other.
- Consume each phenotype run's `parts/` directory as a Parquet dataset. This is
  the sole result contract; there is no consolidated result file.

## Comparing BGEN probability widths

The strict paper matrix now rejects mixed widths and phased records before
launching Step 2. This check applies to the benchmark. The g association
CLI retains its existing BGEN support.

Check the probability width and phase flag of every record in the final
BGEN before using REGENIE as a reference. Selecting variants can change
the first record. In a [synthetic binary test](../development/regenie-parity-suite.md#mixed-bgen-probability-widths)
with REGENIE 4.1 and 4.1.3, changing only the encoding width of that
record changed results for later variants.

For a mixed-width input, prepare separate unphased reference panels, one
per width. Copy the original variant records in file order and keep the
sample order and test settings fixed. Match each result by chromosome,
position, ID and both alleles. Verify `N` and `A1FREQ` before comparing
test statistics. Phased input needs independent validation.

## Comparing quantitative traits with different samples

For each trait, compare the default per-phenotype run in `g` to a separate
REGENIE Step 2 run on that trait. Keep the same covariates, prediction file,
variant list and allele orientation. Verify the ordered participant pairs.
The [paired comparison checks](../development/regenie-parity-suite.md#sample-pairs-in-comparisons)
reject different pairs with the same concatenated REGENIE identifier.
Two traits can have the same sample count and different people.

A joint REGENIE 4.1.3 run can change the estimate for one trait when a
second trait brings in additional people. This can happen even when the
first trait's own rows and per-variant counts remain fixed. If grouping
reference runs, use identical sample selections within a group and verify
agreement with the separate runs. Choosing complete cases across all traits
changes the question by restricting the sample to their intersection.
See the [synthetic comparison](../development/regenie-parity-suite.md#quantitative-traits-with-partial-sample-overlap).

## Versioning Expectations

Until the project declares a stable release:

- CLI and TOML behavior in the current checkout is authoritative.
- Defaults can change; use `crates/interface/src/config.default.toml` for the exact
  current values.
- Output schema changes are guarded by manifest/schema versions but may still
  evolve.
- Performance assumptions are workload-dependent and should be re-measured on
  the target machine.

## Variant selection and INFO

On the public three-chromosome hard-call example, REGENIE v4.1 reports
`INFO=1` for every variant. The native `INFO` column measures a dosage-variance
ratio and can be below one on the same hard calls. With probabilistic BGEN
genotypes, REGENIE 4.1.3 uses the uncertainty in genotype probabilities.
The two measures can select different variants at the same threshold,
even if the retained counts match. Define a common variant list externally
before comparing association statistics. Check the variant keys and both
alleles for every trait. The [panel preparation tools](../development/regenie-parity-suite.md#freezing-a-common-variant-panel)
can select the intersection across specified sample sets and bind the
selection to one BGEN export. The [native dosage selector](../development/regenie-parity-suite.md#selecting-by-native-dosage-info-before-association)
computes the g measure from genotypes and ordered participant lists before
association testing and pins the Oxford SAMPLE used for selection.
For comparisons requiring identical literal
keys, the optional preparation flag `--canonicalize-chromosomes` converts
`01` through `09` in a new panel and records the original spellings.
The g association CLI retains the original chromosome labels.
See [column definitions](algorithm.md) and the [public comparison](../development/regenie-parity-suite.md#running-the-comparison).
