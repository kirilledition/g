# Public API

## This crate owns

Canonical immutable run-planning contracts and validated numeric policy shared
by Rust domain crates.

## Public types

`RunPlan` and its input, compute, correction, output, phenotype-group, enum,
and validated finite numeric components. Association mode and chunk size live
directly on `RunPlan`; they are not wrapped in a one-use analysis DTO.

The optional `InputPlan.minimum_info` distinguishes no filter from an explicit
zero. `MinimumInfo` validates finite binary64 cutoffs in `[0, 1]` when
parsing CLI, TOML and serialized inputs. `InfoScope::Joint` requires both
the union and the phenotype to pass, while `InfoScope::PerPhenotype`
uses only the phenotype sample. Unfiltered plans keep their original
serialized input fields.

## Public functions

Deterministic compute-group and output-directory identifier helpers.

## This crate must not expose

BGEN decoding, sample/phenotype parsing, output writer sessions, callback queues, JAX side effects, telemetry writers, or PyO3 classes.

## Performance constraints

Keep DTO construction deterministic and allocation-visible. Run plans contain
request-derived policy, not fixed scheduler capacities, decode tiling, or
backend-selection implementation state. Fixed input invariants such as
`(FID, IID)` sample identity do not belong in the plan. Do not add hot-path
parsing, I/O, or JSON round trips here.

## Allowed downstream users

`g-interface`, `g-output`, `g-engine`, `g-runner`, and the root PyO3 crate.
