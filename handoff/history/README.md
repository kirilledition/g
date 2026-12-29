# Historical changes

Three source changes were recovered from Git objects. Apply each independently in a clean worktree at the listed base. They preserve earlier work for comparison. Their APIs, assumptions and tests may be obsolete.

| Patch | Base | Subject |
| --- | --- | --- |
| [bgen-tail.patch](bgen-tail.patch) | `823923fe281dfdaec88dafeca0f67a47f4163c10` | Allocate a contiguous buffer for a partial final chunk |
| [output-labels.patch](output-labels.patch) | `f0aca19d55a37d94baef9b3a66938173f9d19118` | Exercise FIRTH and SPA labels in the output writer |
| [nix-gpu.patch](nix-gpu.patch) | `6ff24455796f8c662475698f2097aa2fc927de6c` | Nix toolchain, JAX setup and tests |

From the repository root with the archive checked out, for example

```bash
patch="$PWD/handoff/history/bgen-tail.patch"
tree="$HOME/Projects/g-worktrees/resume-bgen-tail"
git worktree add -b resume-bgen-tail "$tree" 823923fe281dfdaec88dafeca0f67a47f4163c10
git -C "$tree" apply --check "$patch" && git -C "$tree" apply "$patch"
git -C "$tree" diff --stat
```

The later native reader benchmark is already in the history at `8365daeb`. The output mode benchmark at `2fbe3721` has the same patch as `920b26f4` in the main history.
