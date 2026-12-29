"""Genotype coding helpers shared by REGENIE compute kernels."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

ALLELE_COUNT_MULTIPLIER = 2.0
EIGHT_BIT_PROBABILITY_DENOMINATOR = 255
PACKED8_DIPLOID_NUMERATOR = 510
# The byte pair indexes 2 * first + second. Include the entire byte
# domain so the lookup preserves the previous arithmetic even for pairs
# outside the probability simplex. Divide once in binary64 on the host.
PACKED8_LINEAR_DOSAGES = tuple(
    (PACKED8_DIPLOID_NUMERATOR - numerator) / EIGHT_BIT_PROBABILITY_DENOMINATOR
    for numerator in range(3 * EIGHT_BIT_PROBABILITY_DENOMINATOR + 1)
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RegenieGenotypeFlipResult:
    """REGENIE-style genotype coding for score and correction lanes.

    Attributes:
        genotype_matrix_by_variant: Candidate genotypes coded to the minor allele when REGENIE would flip.
        flip_mask: Per-candidate flag indicating that beta must be flipped back for A1 output.

    """

    genotype_matrix_by_variant: jax.Array
    flip_mask: jax.Array


def divide_packed8_values(values: jax.Array, scale: int) -> jax.Array:
    """Divide packed8 integers or moments with the same rounding as native binary64 division."""
    if not jax.config.x64_enabled:
        raise RuntimeError("Packed8 statistics require JAX x64.")
    # XLA can replace division by a scalar constant with multiplication by
    # a rounded reciprocal. Preserve each vector division, including the
    # intermediate rounding of the sum before dividing by the sample count.
    values, divisor = jax.lax.optimization_barrier((values, jnp.full_like(values, scale, dtype=jnp.float64)))
    return values.astype(jnp.float64) / divisor


def decode_packed8_linear_dosage(packed_probability_pairs_by_variant: jax.Array) -> jax.Array:
    """Decode both packed8 bytes to quantitative dosages without a float32 intermediate."""
    if not jax.config.x64_enabled:
        raise RuntimeError("Packed8 statistics require JAX x64.")
    pairs = jnp.asarray(packed_probability_pairs_by_variant, dtype=jnp.int32)
    reference_numerator = 2 * pairs[:, :, 0] + pairs[:, :, 1]
    lookup = jnp.asarray(PACKED8_LINEAR_DOSAGES, dtype=jnp.float64)
    return lookup[reference_numerator]


def decode_packed8_firth_genotypes(
    packed_probability_pairs_by_variant: jax.Array,
    native_genotype_mean: jax.Array,
) -> RegenieGenotypeFlipResult:
    """Orient selected Firth candidates before rounding their dosages.

    Args:
        packed_probability_pairs_by_variant: Selected unphased probability pairs.
        native_genotype_mean: Original allele means for the selected rows.

    Returns:
        Oriented dosages and the mask for restoring reported effect signs.

    """
    # Match the score kernel's comparison even for higher-precision input means.
    flip_mask = jnp.asarray(native_genotype_mean, dtype=jnp.float32) > 1.0
    pairs = jnp.asarray(packed_probability_pairs_by_variant, dtype=jnp.int32)
    reference_numerator = 2 * pairs[:, :, 0] + pairs[:, :, 1]
    # Subtracting a rounded dosage near two from two loses low-order bits.
    numerator = jnp.where(flip_mask[:, None], reference_numerator, PACKED8_DIPLOID_NUMERATOR - reference_numerator)
    dosage = divide_packed8_values(numerator, EIGHT_BIT_PROBABILITY_DENOMINATOR)
    return RegenieGenotypeFlipResult(
        genotype_matrix_by_variant=jax.lax.optimization_barrier(dosage.astype(jnp.float32)),
        flip_mask=flip_mask,
    )


def decode_packed8_probability_pairs_to_regenie_score_genotypes(
    packed_probability_pairs_by_variant: jax.Array,
    genotype_flip_mask: jax.Array,
) -> jax.Array:
    """Decode packed probabilities directly to REGENIE minor-allele coding.

    Args:
        packed_probability_pairs_by_variant: Variant-major uint8 probability pairs.
        genotype_flip_mask: Per-variant flag selecting the opposite allele dosage.

    Returns:
        Variant-major minor-allele dosage matrix decoded on the active JAX device.

    """
    probability_values = jnp.asarray(packed_probability_pairs_by_variant, dtype=jnp.float32)
    homozygous_reference_probability_byte = probability_values[:, :, 0]
    heterozygous_probability_byte = probability_values[:, :, 1]
    native_dosage_numerator = (
        float(PACKED8_DIPLOID_NUMERATOR)
        - (ALLELE_COUNT_MULTIPLIER * homozygous_reference_probability_byte)
        - heterozygous_probability_byte
    )
    score_dosage_numerator = jnp.where(
        genotype_flip_mask[:, None],
        (ALLELE_COUNT_MULTIPLIER * homozygous_reference_probability_byte) + heterozygous_probability_byte,
        native_dosage_numerator,
    )
    return score_dosage_numerator / float(EIGHT_BIT_PROBABILITY_DENOMINATOR)


def build_regenie_flipped_genotypes(
    genotype_matrix_by_variant: jax.Array,
    native_genotype_mean: jax.Array,
) -> RegenieGenotypeFlipResult:
    """Code variant-major genotypes the way REGENIE does before testing.

    Args:
        genotype_matrix_by_variant: Variant-major dosage matrix.
        native_genotype_mean: Native per-variant genotype mean.

    Returns:
        Flipped genotype matrix and per-variant flip mask.

    """
    genotype_mean = jnp.asarray(native_genotype_mean, dtype=genotype_matrix_by_variant.dtype)
    flip_mask = genotype_mean > 1.0
    flipped_genotype_matrix_by_variant = jnp.where(
        flip_mask[:, None],
        ALLELE_COUNT_MULTIPLIER - genotype_matrix_by_variant,
        genotype_matrix_by_variant,
    )
    return RegenieGenotypeFlipResult(
        genotype_matrix_by_variant=flipped_genotype_matrix_by_variant,
        flip_mask=flip_mask,
    )
