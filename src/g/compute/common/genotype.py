"""Genotype coding helpers shared by REGENIE compute kernels."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

ALLELE_COUNT_MULTIPLIER = 2.0
EIGHT_BIT_PROBABILITY_DENOMINATOR = 255
PACKED8_DIPLOID_NUMERATOR = 510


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


def decode_packed8_probability_pairs_to_variant_major_dosage(
    packed_probability_pairs_by_variant: jax.Array,
) -> jax.Array:
    """Decode validated unphased 8-bit BGEN probability pairs to variant-major dosage.

    Args:
        packed_probability_pairs_by_variant: Variant-major uint8 probability pairs.

    Returns:
        Variant-major dosage matrix decoded on the active JAX device.

    """
    probability_values = jnp.asarray(packed_probability_pairs_by_variant, dtype=jnp.float32)
    homozygous_reference_probability_byte = probability_values[:, :, 0]
    heterozygous_probability_byte = probability_values[:, :, 1]
    return (
        float(PACKED8_DIPLOID_NUMERATOR)
        - (ALLELE_COUNT_MULTIPLIER * homozygous_reference_probability_byte)
        - heterozygous_probability_byte
    ) / float(EIGHT_BIT_PROBABILITY_DENOMINATOR)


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
    # Byte products and sums through 510 are exact. Widen the numerator
    # before division so the score never sees a rounded single-precision ratio.
    return score_dosage_numerator.astype(jnp.float64) / float(EIGHT_BIT_PROBABILITY_DENOMINATOR)


def compute_diploid_genotype_mean(
    genotype_matrix_by_variant: jax.Array,
    native_genotype_mean: jax.Array | None,
) -> jax.Array:
    """Compute per-variant genotype means from native statistics when available.

    Args:
        genotype_matrix_by_variant: Variant-major dosage matrix.
        native_genotype_mean: Optional native per-variant genotype mean.

    Returns:
        Per-variant genotype means in the genotype matrix dtype.

    """
    if native_genotype_mean is None:
        return jnp.mean(genotype_matrix_by_variant, axis=1)
    return jnp.asarray(native_genotype_mean, dtype=genotype_matrix_by_variant.dtype)


def build_regenie_flipped_genotypes(
    genotype_matrix_by_variant: jax.Array,
    native_genotype_mean: jax.Array | None,
) -> RegenieGenotypeFlipResult:
    """Code variant-major genotypes the way REGENIE does before testing.

    Args:
        genotype_matrix_by_variant: Variant-major dosage matrix.
        native_genotype_mean: Optional native per-variant genotype mean.

    Returns:
        Flipped genotype matrix and per-variant flip mask.

    """
    genotype_mean = compute_diploid_genotype_mean(
        genotype_matrix_by_variant,
        native_genotype_mean,
    )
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
