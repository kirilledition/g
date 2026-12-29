# Vendored OpenXLA FFI headers

These three header-only external FFI files were copied byte-for-byte from the
official `jaxlib==0.11.1` Linux wheel installed on 2026-12-29:

- `jaxlib/include/xla/ffi/api/api.h`
  (`sha256:1426ea8206a1b9f1824f460572ea731665eb7cb9def1f0fc166b13df4b955ad0`)
- `jaxlib/include/xla/ffi/api/c_api.h`
  (`sha256:9847993912aa1aadb2dac4af16eeb9d8bae3f470905b519977d1d09b3f37eedf`)
- `jaxlib/include/xla/ffi/api/ffi.h`
  (`sha256:0878473a1ee35fdd9ff15424d46a44602fb53019f0d0a9f5117abdb386c35129`)

The headers declare XLA FFI C API version 0.4 and state that this external
interface is header-only with no dependencies beyond the C++ standard library.
Every CUDA crate verifies all three header hashes at its build boundary before
compiling a translation unit against them. The shared verifier keeps the frozen
hash manifest identical for both consumers without introducing a runtime
dependency.
Their upstream source paths are under
<https://github.com/openxla/xla/tree/main/xla/ffi/api>. The accompanying
standard Apache License 2.0 text is copied from
<https://github.com/openxla/xla/blob/main/LICENSE>
(`sha256:43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1`).
Upstream does not publish a repository-level `NOTICE` file. The jaxlib wheel's
aggregate dependency license is intentionally not vendored because this crate
does not copy those dependencies.

No NVIDIA header or binary is vendored with these repository-owned headers.
Runtime architecture and deployment behavior are documented with each crate
that consumes this private native capability; this file records only
third-party provenance.
