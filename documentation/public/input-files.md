# Input Files

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | main branch as of 2026-06-30 input file contracts | Public user docs |

This page is the canonical user-facing input contract for `g regenie`.

For the statistical use of each input, see [Algorithm](algorithm.md). For the
CLI names and TOML mapping, see [CLI](cli.md) and [Configuration](configuration.md).

## Required Files

| Input | CLI | TOML | Required |
| --- | --- | --- | --- |
| BGEN genotype file | `--bgen` | `[input].bgen` | Yes. |
| Sample file | `--sample` | `[input].sample` | Yes. |
| Phenotype table | `--phenoFile` | `[input].pheno_file` | Yes. |
| Phenotype columns | Repeated `--phenoCol` | `[input].pheno_columns` | Yes. |
| Covariate table | `--covarFile` | `[input].covar_file` | Required when covariates are selected. |
| Covariate columns | Repeated `--covarCol` | `[input].covar_columns` | Select at least one when supplying a covariate table. |
| Step 1 prediction list | `--pred` | `[input].pred` | Yes. |

## Genotypes

`g` currently supports Layout 2 BGEN for Step 2 scans. This includes the
uncompressed and zlib encodings defined by BGEN v1.2 and the Zstandard
compression extension added by
[BGEN v1.3](https://www.chg.ox.ac.uk/~gav/bgen_format/spec/latest.html).

Supported:

- Layout 2 genotype input with uncompressed, zlib, or Zstandard variant
  blocks.
- Oxford `.sample` files through `--sample`.

`--sample` is required. Sample identities are loaded from that Oxford `.sample`
file, not from identifiers embedded in the BGEN. Adjacent `.sample` files are
not discovered implicitly.

Unsupported options, which are absent from the CLI and rejected as unknown:

- `--bed`
- `--pgen`
- variant filtering through `--extract` and `--exclude`
- sample filtering through `--keep` and `--remove`

Eligible GPU runs select the packed8 fast path automatically, including
multi-phenotype groups and groups with different aligned sample selections.
Before using it, the engine validates that every BGEN variant is compatible
with the no-missing diploid 8-bit representation. The scan also rejects invalid
probability lengths, normalization sums, padding, reserved flags, and nonzero
probabilities for missing samples before choosing a delivery format. Both typed
outcomes—packed8 compatible and dosage required—are cached by a file-identity,
timestamp, size, and dimension fingerprint under the user cache directory. The exact opened file is checked
after indexing, before and after compatibility validation, and around genotype
delivery, so a source changed during a run fails. Cache-directory lookup or persistence
failures trigger an uncached scan and do not disable packed8. Otherwise-supported
biallelic diploid Layout-2 variants with missing values, phased probabilities,
or a bit depth other than 8 fall back to dosage delivery. Multiallelic,
non-diploid or otherwise unsupported input fails instead
of falling back. Compatibility validation and packed8 selection are internal
policies rather than configuration keys.

When that validated representation is stored in zlib-compressed Layout-2
blocks, the GPU path transfers the raw DEFLATE members and decodes them with
nvCOMP on the active device. Uncompressed and Zstandard blocks remain fully
supported through host packed8 decoding; this difference is an internal
delivery policy and does not change accepted BGEN input or output semantics.

For CPU and GPU dosage delivery, a record above eight bits per probability
widens the whole chunk to `float64`. Check [memory per chunk](performance-guide.md#choosing-a-chunk-width)
before choosing `--bsize`. For comparisons with REGENIE, check the
[probability widths and phasing](compatibility.md#comparing-bgen-probability-widths)
of the final variant panel.

## Sample Identity

Sample alignment always uses the `(FID, IID)` pair. Both values must be
non-empty, and each pair must be unique. There is no public IID-only matching
mode. The same identity rule applies across the Oxford `.sample` file,
phenotype rows, covariate rows, and prediction rows.

The Oxford `.sample` header must contain `ID_1` and `ID_2`, and its following
type row must mark both columns with type `0`. `ID_1` supplies `FID` and `ID_2`
supplies `IID` for the other inputs. The columns may appear anywhere in the
sample header; their names and types are required. Fields are separated by
ASCII whitespace, as defined by the Oxford format; Unicode whitespace is not a
delimiter.

## Phenotypes And Covariates

Phenotype and covariate tables are parsed by the native Rust path. Tables are
expected to include both `FID` and `IID`.

Column selection rules:

- Repeat `--phenoCol` for each phenotype.
- Repeat `--covarCol` for each covariate.
- Select each column only once per table. `FID` and `IID` are reserved for
  sample matching and cannot be selected as phenotypes or covariates.
- Multiple phenotypes write one output run per phenotype.

For an intercept-only design, omit both the covariate file and the column
selection. After merging TOML and CLI options, `g` rejects a file without
selected columns or selected columns without a file. For example,
`--covarFile covariates.tsv --covarCol age --covarCol sex` includes the
intercept, age, and sex.

Selected phenotype, covariate, and identity column names must occur
exactly once in their table header; ambiguous selected columns are rejected.
Duplicate unselected columns do not affect the analysis. Oxford sample headers
must likewise contain unambiguous `ID_1` and `ID_2` columns.

Binary phenotypes use REGENIE-style coding:

| Input value | Internal value |
| --- | --- |
| `1` | Control, recoded to `0`. |
| `2` | Case, recoded to `1`. |

All of Us preparation, Workbench preflight and the engine require a decimal
value of exactly `1` or `2`. For example, `1.00` and `20e-1` are valid.
They reject `1.00000001` and `1.99999999` even though these round to allowed
codes in float32. They also reject `1.00000000000000001`, which rounds to
`1` even in float64.

After trimming whitespace, the missing tokens in phenotype and covariate
tables are the empty string, `NA`, `NaN`, `nan`, and the exact text `-9`.
For quantitative traits and covariates, `-9.0` and `-999` are observed values.
These rules do not apply to identifiers or LOCO predictions.

For each sample considered for analysis, a missing selected covariate excludes
the row. The engine still checks the other selected covariates in that row.
For example, `age=NA` and `sex=inf` cause an error in either column order.

The engine reads quantitative phenotypes, covariates, and selected LOCO
predictions in `float64` and keeps that precision through sample alignment
and transfer to the compute backend. Values that would become infinite in
`float32` remain invalid. This input precision change affects the run
fingerprints. Start a new run for results produced with the older table
reader.

The native reader and Workbench preflight accept a leading UTF-8 byte order
mark in phenotype and covariate TSV files. Remove that mark for the paper
benchmark because upstream REGENIE expects a literal `FID` header. Workbench
and the paper benchmark validate numeric values in selected columns across
the entire input table. This includes rows outside the Oxford sample or with
all selected phenotypes missing. The engine alone can skip numeric parsing
for unmatched rows and for covariates on rows with no observed trait.

For comparisons with upstream REGENIE v4.1, use `NA` for missing table
values. The paper benchmark rejects empty fields, `NaN`, and literal `-9`
in selected data columns. It also rejects any selected table value or LOCO
prediction that parses as `-999` in double precision, since upstream uses
that number to mark missing data. Confirm the source encoding before
recoding any observations. LOCO predictions must be present and finite.

Rows must still physically contain each selected field: `FID`, `IID`, selected
phenotype columns, and selected covariate columns. A structurally short row that
ends before one of those columns fails instead of being treated as missing. Use
an explicit empty field with the delimiter present, such as a trailing tab for
the final selected column, when the intended value is missing.
Empty `FID` or `IID` fields always fail, including on rows that do not match the
sample file or would otherwise be excluded for missing phenotype or covariate
values.

`--catCovarList` is not accepted and fails as an unknown option.

## Step 1 Predictions

`--pred` must point to a prediction list produced by upstream REGENIE Step 1.
`g` does not produce Step 1 predictions.

Each prediction-list row maps one phenotype to one LOCO prediction file. Relative
LOCO paths are resolved from the prediction-list directory. Run manifests record
the prediction-list content hash and the content hash of each selected LOCO file
for the phenotype or compatible compute group, so changing a referenced LOCO file
prevents resume even when the prediction-list file itself is unchanged. Prediction
lists, LOCO files and Oxford SAMPLE files use LF or CRLF to end a row.
Within a row, spaces, horizontal tabs, form feeds and carriage returns
separate fields. A vertical tab or nonbreaking space is part of the field.
Use UTF-8 without a byte order mark for these files.

Each LOCO header starts with `FID_IID`; every following sample token must encode
non-empty FID and IID values joined by an underscore. Underscores inside either
identifier are supported: `family_1` and `person1` match the complete token
`family_1_person1`. Header tokens must be unique. Different sample pairs that
produce the same joined token, such as `(a_b, c)` and `(a, b_c)`, are ambiguous
and are rejected.

Workbench preflight checks the format and uniqueness of every LOCO sample
key, including columns outside the analysis. Every selected sample must have
a finite numeric prediction for the requested chromosome. Prediction values for samples excluded from that phenotype's
analysis are not used; upstream REGENIE's `NA` entries for those samples are
accepted. Full row lengths and source fingerprints are still validated,
including excluded columns.

For human REGENIE predictions, chromosome `X`, `chrX`, and numeric `23` match
the same LOCO row. A file containing multiple rows with these equivalent labels
is rejected. This label matching does not change the supported genotype ploidy.

Step 2 statistics depend on the prediction file, trait mode, covariates,
chromosome, and aligned sample set. Changing the prediction list can change
results even when the tested BGEN file is unchanged.

## Multi-Phenotype Sample Semantics

`[compute] multi_phenotype_sample_mode` controls how `g` aligns rows for multiple
requested phenotypes:

- `per-phenotype` (default): each phenotype uses its own complete-case sample set.
  This is the statistical equivalent to running each phenotype in a separate
  single-phenotype CLI run with identical options.
- `complete-case`: all requested phenotypes share one intersection of complete
  phenotype and covariate rows.

Every phenotype run manifest records the selected mode, the aligned sample count,
the sample-set fingerprint, the covariate-design fingerprint, and the prediction
alignment fingerprint used for that phenotype. Resume treats these fields as
result-affecting, so a per-phenotype output cannot be resumed as complete-case
output or vice versa.

This is a statistical choice, not only an execution strategy:

- Use `per-phenotype` when you want each trait to be analyzed on its own largest
  non-missing sample.
- Use `complete-case` when you want all traits analyzed on the same cohort
  (for strict per-trait comparability) or when missingness is nearly identical.

`complete-case` can change test statistics when phenotype missingness differs across
traits because it changes `sample_count`, covariate projections, and LOCO alignment
for every phenotype in the command. In that situation, this mode can bias or lose
power for phenotypes with trait-specific missingness patterns.

Performance implications:

- `per-phenotype` may still group traits that share compatible complete-case
  samples internally and therefore can reuse some startup and decode work.
- `complete-case` usually increases sample-mask and projection reuse because one
  shared sample intersection is computed once, but it can lower effective sample
  size versus per-phenotype analysis.

For full definitions and implementation details, see
[Algorithm > Multi-Phenotype Behavior](algorithm.md#multi-phenotype-behavior) and
[Configuration](configuration.md#cli-to-toml-mapping) for the exact
TOML setting name.
