# Performance Discovery Playbook

| Status | Applies to | Owner |
| --- | --- | --- |
| Pre-release draft | main branch as of 2026-06-30 performance discovery workflow | Performance maintainers |

Use this playbook to identify and rank optimization opportunities for one
workload. Record the evidence and propose a small, testable change for each
finding. Leave implementation for a separate task.

## Login-Node-Safe Preparation

On the gauss login node, review the code, inspect existing measurements, and
plan the run. Start with `just help` and the [command reference](justfile.md).
Use [GPU and clusters](../public/gpu-and-clusters.md) to choose the resources
for the workload. Run builds, data preparation, benchmarks, and large test
suites on compute nodes.

For a CPU workload, request an allocation on `cantor` or another available
CPU node. For example, the following recipe submits the native BGEN benchmark
through SLURM.

```bash
just profile-rust-criterion
```

For GPU profiling on `landau`, run a smoke test first. Review its output
before submitting the full profile. Use a separate output directory for each
run.

```bash
just slurm-gpu-just profile-app-full-smoke tool.output_dir=data/profiles/chr22-smoke
just profile-app-full tool.output_dir=data/profiles/chr22-full
```

Keep profile, benchmark, and trace artifacts under ignored paths such as
`data/profiles/` or `results/`. Never commit those artifacts.

## Discovery Steps

1. Define the target.
   State the exact path, command, workload, or user-facing scenario being
   investigated. Include the current commit SHA.

2. Record the baseline before proposing changes.
   Capture the command, host or SLURM node, date, data path, workload size,
   relevant environment variables, and artifact location. A baseline signal may
   be a profiler trace, stage timing, cProfile entry, Criterion median, memory
   profile, output-size measurement, or a reproducible dry-run plan for a
   planning-only task.

3. Isolate the suspected bottleneck.
   Connect the baseline to a specific hot function, stage, kernel, I/O phase,
   allocation site, synchronization point, or benchmark group. If the signal
   only says "the command is slow", keep the finding in discovery notes.

   For startup findings, separate first-process costs from amortizable costs.
   Python imports, JAX plugin discovery, backend initialization, and dynamic
   library loading are unavoidable for a fresh Python process. Before proposing
   import or backend changes, include either a same-process hot measurement or a
   multi-phenotype measurement that shows the cost still matters after users can
   batch work in one process. Use
   `just slurm-gpu-just bench-linear-startup-gpu`
   for quantitative Step 2 startup questions.

   GLA-43 measured this on 2026-06-09: fresh CPU median was 15.77s versus
   6.79s for hot same-process CPU, and fresh GPU median was 22.51s versus
   2.14s for hot same-process GPU. The production decision was to keep backend
   validation intact and prefer batching/repeated API calls in one process over
   import-boundary cleanup unless a future profile remains slow after this
   amortization.

   GLA-92 measured native BGEN callback handoff on 2026-06-12. The top three
   pre-release bottlenecks were:

   - Default no-recorder callback delivery still paid diagnostic timing
     scaffolding: `native_delivery`, bounded queue put/get, callback dispatch,
     and writer materialization paths called `perf_counter` or transfer
     metadata helpers even when no stage timing recorder existed.
   - Stage timing collection is intentionally expensive and must remain opt-in:
     the same 10k no-op callback benchmark took 0.273551s with timing off
     before the change versus 0.546594s with aggregate timing enabled.
   - The host/device and binary-result side paths can dominate small chunks:
     transfer metadata and binary diagnostic summaries materialized data even
     when the consuming recorder or telemetry session was absent.

   The implemented change keeps exact/aggregate timing behavior unchanged but
   adds no-recorder fast paths for callback queueing, worker consumption,
   host-to-device transfer helpers, output writer timing metadata, and binary
   telemetry summaries. The comparable CPU no-op benchmark improved from
   0.273551s to 0.239686s for 10k chunks with timing off. A temporary
   pre-change GPU worktree comparison on `landau` improved the queue-only
   timing-off case from 0.015694s to 0.015254s for 1k chunks; host-to-device
   results were noisy and should be treated as profiling evidence, not a
   claimed speedup.

   Representative post-change SLURM microbenchmarks:

   - CPU queue-only timing off: 0.029596s for 1k chunks; aggregate timing:
     0.054915s.
   - CPU host-to-device timing off: 0.087803s for 1k chunks; aggregate timing:
     0.133750s with 0.087072s in `host_to_device_transfer`.
   - GPU queue-only timing off: 0.018510s for 1k chunks; aggregate timing:
     0.072656s.
   - GPU host-to-device timing off: 0.321054s for 1k chunks; aggregate timing:
     0.194872s with 0.145171s in `host_to_device_transfer`.

   End-to-end validation used binary-hot GPU smoke with exact stage timing on a
   100-variant BGEN slice. The warm same-process no-final trial wrote
   `stage_timings/traits1_variant_major_default_batch2048_capacity16384/warm_same_process_no_final.json`
   and took 90.888877s including first-run GPU compilation; the hot same-process
   no-final trial took 0.394637s.

4. Propose the smallest plausible change.
   Describe one implementation direction, the files likely to change, expected
   benefit, and known risks. Do not bundle adjacent cleanup or broader rewrites.

5. Name the validation command.
   Give the exact command to validate the proposed change. Start with a smoke
   test when available, then state which full runs are needed before merging.

6. State non-goals.
   Exclude statistical-mode changes, data preparation, output contract changes,
   unrelated refactors, and any further profiling outside the proposed scope.

7. Rank findings.
   Rank only findings with a baseline signal. Use impact, confidence, and
   implementation risk:

   | Rank | Meaning |
   | --- | --- |
   | P1 | Strong measured signal, narrow change, clear validation command. |
   | P2 | Measured signal, plausible narrow change, moderate validation cost or risk. |
   | P3 | Useful but small, risky, or blocked on extra confirmation. |
   | Backlog | Speculative, duplicate-prone, broad, or missing a baseline signal. |

## Required Discovery Output

Record each finding in the discovery notes using this template.

```text
Finding: <short title>
Rank: <P1/P2/P3/Backlog>
Baseline signal:
<Command, host/node, commit, workload, artifact path, and measured signal.>
Suspected bottleneck:
<Specific stage, function, kernel, I/O phase, allocation, or synchronization.>
Proposed change:
<Small implementation direction and likely files.>
Validation command:
<Exact command a follow-up should run.>
Non-goals:
- <Explicit exclusion.>
Related work:
<Matching benchmarks, existing changes, or earlier findings.>
```

## Check for Related Work

Search previous reports, commit history, and open pull requests for the
affected module, bottleneck, or optimization technique. Link matching work in
the notes and explain which questions remain open. Combine duplicate findings
and keep speculative ideas in the backlog until measurements support them.

## Completion Checklist

- Record the baseline, command, and artifact location.
- Run heavy work on a compute node.
- Rank findings and state their scope and non-goals.
- Document related work and any missing evidence.
- Give a reproducible validation command for each proposed change.
