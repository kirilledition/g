# **AI Agent Instructions for GWAS Engine**

You are an AI coding assistant working on high-performance GPU-accelerated GWAS engine with JAX

## **Environment & Tooling**

* **Package Management:** uv (Python).
* **Library documentation:** In this repository, use the [find-docs skill](.codex/skills/find-docs/SKILL.md) with `nix develop --command ctx7` for Context7 lookups. This takes precedence over user-level Context7 MCP instructions.
* **Task Runner:** just. Always check the Justfile for available project-specific commands.  
* **Linting & Formatting:** Ensure code passes before committing (use nix develop):  
  * just check
  * just test
* Implement new features in separate Git worktrees under `~/Projects/g-worktrees`. Push the branch history to GitHub. After integration into `main`, remove the worktree.
* On gauss, use SLURM `srun` on `landau` for NVIDIA GPU jobs. Use `cantor` or another free CPU node with all allocated cores for CPU workloads. Keep builds, heavy computation and large test suites off the login node.
   
## **Repository Structure**

* src/: Python package and Rust bindings.
* crates/ and native/: Rust workspace and native CUDA support.
* tests/: Pytest suite for mathematical regressions and correctness.  
* tooling/: Hydra-based internal CLI tools and reusable development tooling modules.
* scripts/: Maintenance scripts for the README code summary.
* data/: Local git-ignored directory for 1KG variants and simulated phenotypes. **Never commit files in this directory.**  
* documentation/: Project documentation.

## **Documentation Rule**

When changing user-facing CLI behavior, configuration, input/output contracts,
runtime behavior, performance assumptions, or deployment workflow, update the
relevant page under documentation/ in the same branch. Run `just docs-build` before
finishing documentation changes.

## **Coding Standards (Strictly Enforced)**

**You must strictly adhere to the rules defined in [styleguide](documentation/development/style-guide.md).** Do not write code without reading it. Key highlights include:

* 100% strict type coverage.  
* Full-word variable names only.  
* No bare tuples for multiple return values (dataclass required).  
* Docstrings must be in Google format without type duplication.
* Default to module-qualified imports.
