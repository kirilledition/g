"""Expand lossless two-bit calls and their exact packed8 moments on the device."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from g.compute.common import compressed_genotype, genotype

SAMPLES_PER_WORD = 16
LOW_BITS = 0x55555555
HIGH_BITS = 0xAAAAAAAA
INVALID_ENCODING_STATUS = 2048


@functools.partial(
    jax.jit,
    static_argnames=(
        "sample_count",
        "compute_variant_count",
        "retain_imputed_dosage_square_sum",
        "collect_sparse_candidate_mask",
    ),
)
def decode_hardcalls(
    words: jax.Array,
    *,
    sample_count: int,
    compute_variant_count: int,
    retain_imputed_dosage_square_sum: bool,
    collect_sparse_candidate_mask: bool,
) -> compressed_genotype.DecodedPacked8DeflateBatch:
    """Restore exact packed8 probabilities and summaries for the full sample order.

    Args:
        words: Variant-major uint32 values holding 16 calls each, lowest bits first.
        sample_count: Number of real samples per row.
        compute_variant_count: Batch width including neutral tail rows.
        retain_imputed_dosage_square_sum: Whether to retain the linear score operand.
        collect_sparse_candidate_mask: Whether to derive Firth sparse decisions.

    Returns:
        Packed8 inputs, exact integer statistics and validation statuses.

    """
    logical_variant_count, word_count = words.shape
    if logical_variant_count < compute_variant_count:
        words = jnp.pad(words, ((0, compute_variant_count - logical_variant_count), (0, 0)))

    # 00 is reference, 01 heterozygous and 10 alternate. A pair of set
    # bits is reserved. The final partial word must have zero unused bits.
    low_bits = words & jnp.uint32(LOW_BITS)
    high_bits = words & jnp.uint32(HIGH_BITS)
    invalid_rows = jnp.any((low_bits & (high_bits >> jnp.uint32(1))) != 0, axis=1)
    final_samples = sample_count % SAMPLES_PER_WORD
    if final_samples:
        invalid_rows |= (words[:, -1] >> jnp.uint32(2 * final_samples)) != 0
    statuses = jnp.where(invalid_rows, jnp.uint32(INVALID_ENCODING_STATUS), jnp.uint32(0))

    # Count in packed form. Widen the per-row counts before multiplication
    # since even 16,513 homozygous alternate samples overflow a uint32 square sum.
    heterozygous = jnp.sum(jax.lax.population_count(low_bits), axis=1, dtype=jnp.uint32).astype(jnp.uint64)
    alternate = jnp.sum(jax.lax.population_count(high_bits), axis=1, dtype=jnp.uint32).astype(jnp.uint64)
    denominator = genotype.EIGHT_BIT_PROBABILITY_DENOMINATOR
    dosage_sums = (heterozygous + 2 * alternate) * denominator
    square_sums = (heterozygous + 4 * alternate) * denominator**2

    sparse_candidate_mask = None
    if collect_sparse_candidate_mask:
        logical_rows = jnp.arange(compute_variant_count) < logical_variant_count
        sparse_candidate_mask = compressed_genotype.compute_packed8_sparse_candidate_mask(
            raw_dosage_sums=dosage_sums,
            zero_counts=jnp.where(logical_rows, sample_count - heterozygous - alternate, 0),
            homozygous_alternate_counts=alternate,
            selected_sample_count=sample_count,
        )

    shifts = jnp.arange(SAMPLES_PER_WORD, dtype=jnp.uint32) * 2
    calls = ((words[:, :, None] >> shifts) & 3).reshape(compute_variant_count, word_count * SAMPLES_PER_WORD)
    calls = calls[:, :sample_count]
    probabilities = jnp.stack((calls == 0, calls == 1), axis=-1).astype(jnp.uint8) * jnp.uint8(denominator)
    return compressed_genotype.build_decoded_packed8_batch(
        packed_probability_pairs_by_variant=probabilities,
        raw_dosage_sums=dosage_sums,
        raw_dosage_square_sums=square_sums,
        sparse_candidate_mask=sparse_candidate_mask,
        statuses=statuses,
        selected_sample_count=sample_count,
        retain_imputed_dosage_square_sum=retain_imputed_dosage_square_sum,
    )
