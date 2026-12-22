# Public API

## This crate owns

Canonical, allocation-preserving data-plane contracts shared between native
genotype producers, the engine, and output consumers.

## Public contracts

The exact opened BGEN source identity, compact shared variant metadata storage
and slices, output-facing chunk statistics, packed nullable `f32` columns, and
the canonical raw-DEFLATE member alignment used by slab producers and consumers.
`VariantMetadataInvariantError` is the dependency-free typed construction error
for malformed parallel columns, identifier offsets, dictionary codes, and slice
ranges. `VariantMetadataStore::from_parts` and `VariantMetadataColumns::new`
return `Result`; there is no public unchecked construction path.

## This crate must not expose

BGEN readers or decoding policy, compute-only statistics, Arrow arrays or
Parquet writers, engine scheduling, runtime policy, or Python bindings.

## Performance constraints

Metadata slices retain one immutable dictionary-coded store through
`Arc` plus a range. Nullable columns retain dense values and an Arrow-compatible
packed validity bitmap. Consumers must move or share these allocations; they
must not introduce row-wise mirrors or crate-boundary copies. Store construction
performs one-time linear validation before publication. Range construction is
constant-time, and accessors do not repeat invariant checks on the hot path.
`VariantMetadataColumns::variant_identifier_byte_count()` reports the exact
UTF-8 size of the selected identifier range. The cached
`maximum_dictionary_value_bytes()` covers the entire shared dictionary,
including entries outside that range. Both queries take constant time.

## Allowed downstream users

`g-genotype`, `g-genotype-cuda`, `g-engine`, and `g-output`.
