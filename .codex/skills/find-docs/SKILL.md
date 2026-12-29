---
name: find-docs
description: Look up current library, framework, SDK, CLI and API documentation for g with the Context7 CLI pinned by the project flake.
---

# Look up documentation

Use the project's Nix shell from the repository root. Keep credentials, private
code, sample data and local paths out of queries.

1. Resolve the official library name unless the user supplied a Context7 ID.

   ```sh
   nix develop --command ctx7 library "Library name" "Specific question"
   ```

2. Choose the official entry that matches the subject and version. Use its
   returned ID, including the leading slash, for a focused query.

   ```sh
   nix develop --command ctx7 docs /owner/project "Specific question"
   ```

3. Use the retrieved material and link the relevant sources. Limit lookups
   to three calls per question. Report failures or unavailable versions.

Inside the development shell, use `ctx7` directly. If Nix is unavailable,
report that limitation. Do not install global tools or change user settings.
For a quota error, suggest `ctx7 login` in the shell or a user-provided
`CONTEXT7_API_KEY` outside the repository.
