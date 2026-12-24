# g-genotype-cuda public API

The crate exposes the versioned internal packed8 DEFLATE FFI target names, an
opaque nvCOMP capability proof, capability initialization, its error type, and
the capability-gated handler addresses. CUDA driver and nvCOMP loading, embedded
PTX modules, kernel launches, workspace construction, descriptor validation,
and XLA buffer validation remain private.

On Linux, `UploadPool` stages immutable compressed input in a bounded
set of pinned host buffers and matching CUDA allocations. `start` returns
a `PendingUpload`, `None` when the caller should use its ordinary transfer,
or an `UploadError` on failure. Only `PendingUpload::finish` can return an
`UploadedSlab`. The caller must retain that lease through the last
asynchronous read of its device pointer. A lease can outlive the pool.

The repository-private `native/cuda-driver` header is implementation support,
not a Rust crate dependency or public contract.
