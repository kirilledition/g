# Public API

## This crate owns

Frontend configuration normalization for canonical TOML plus the native CLI
dispatch frontend invoked by the installed Python console bootstrap. The CLI
accepts `--config` and the supported REGENIE step 2 flags; native tuning is
TOML-only.

The CPU BGEN option `--minINFO` maps to `[input] minimum_info`. It accepts
finite binary64 thresholds from zero to one inclusive. Supplying zero
activates the posterior filter. With a cutoff, `--info-scope` or
`[input] info_scope` selects `joint` (default) or `per-phenotype`. A
scope without a threshold is invalid. Without either setting, the original
dosage-based INFO output is preserved.

## Public types

CLI dispatch payloads consumed by `g-runner`.

## Public functions

Dispatch the native CLI frontend. TOML serialization, validation, and plan
compilation are implementation details.

## This crate must not expose

Runtime setup, BGEN opening, sample alignment, output writing, JAX backend choices after planning, or PyO3 lifecycle state.

## Performance constraints

Keep work at config/build time only. Do not perform data-file scans or
compute-side effects, and do not mirror fixed engine or reader policy as fake
configuration fields.

## Allowed downstream users

`g-runner` only.
