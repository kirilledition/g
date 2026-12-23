# g-compute-cuda public API

The crate exposes stable internal target names and handler addresses for
Firth components and compact pseudo-logistic updates. Both handlers require
the same opaque proof from capability initialization. The crate also exposes
the initialization error type. CUDA driver loading, PTX modules, kernel
launches, and XLA buffer validation remain private.

The repository-private `native/cuda-driver` header is implementation support,
not a Rust crate dependency or public contract.
