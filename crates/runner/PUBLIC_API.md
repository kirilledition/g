# Public API

## This crate owns

Python-free native CLI lifecycle coordination above interface, runtime, and
engine crates, including JAX process policy and terminal rendering.

## Public types

`NativeRunHost`, `NativeRunInterruption`, `NativeRunFailure`, `CliRunResult`,
runner-owned JAX runtime observations, and the mode-specialized
`JaxAssociationBackendPlan`. Backend construction receives the canonical
`g-plan::Device` separately from this mode-specialized plan. The backend plan
borrows canonical `g-plan` kernel policy rather than redefining scalar
settings. The Python host names no `g-runtime` type.
`NativeRunHost` preserves typed backend and startup interruptions for the
engine lifecycle and signal-derived exit status. Ordinary backend failures
retain their diagnostic and abort behavior.

## Public functions

`run_cli` dispatches the CLI, resolves the plan's telemetry mode and output
layout into a generic `g-runtime::NativeRunSessionPolicy`, owns process-global
setup, constructs terminal output, and invokes the coordinated engine run
exactly once per compiled run. It rejects an incompatible process-global
logging topology under the runtime-state lock before opening run files or
starting asynchronous writers. Native thread policy is configured before engine
preparation. Explicit resumes defer JAX setup and backend construction until
the prepared engine reports pending chunks; completed resumes still validate
compatibility with any JAX policy already configured in the process. Fresh runs
initialize the backend before engine preparation, preserving startup failure
behavior without newly initialized output manifests.

Completed paths survive late signals and diagnostic shutdown errors. A
signal after output completion prevents a subsequent batch entry from
starting. Failures and flushed interruptions retain their original status.

## This crate must not expose

PyO3, NumPy, JAX objects, user configuration DTOs, direct output writers, or a
second engine scheduler.

## Allowed downstream users

The root PyO3 extension only.
