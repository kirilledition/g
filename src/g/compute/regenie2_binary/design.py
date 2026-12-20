"""Recover the binary nuisance subspace when a direct QR loses precision."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class SplitMatrix:
    """Nonoverlapping parts of a matrix whose entries have magnitude at most one.

    Attributes:
        leading: Values rounded to the first fixed-point grid.
        middle: Residuals rounded to the finer grid.
        remainder: All remaining bits of the input.

    """

    leading: jax.Array
    middle: jax.Array
    remainder: jax.Array


def split_matrix(matrix: jax.Array, bits: int) -> SplitMatrix:
    """Separate two fixed-point parts without rounding away the remaining bits."""
    grid = float(2**bits)
    leading = jnp.rint(matrix * grid) / grid
    residual = matrix - leading
    middle = jnp.rint(residual * (grid * grid)) / (grid * grid)
    return SplitMatrix(leading=leading, middle=middle, remainder=residual - middle)


def apply_basis_change(covariates: jax.Array, transform: jax.Array) -> jax.Array:
    """Evaluate a cancellation-prone basis change up to positive column scales.

    Scale by powers of two so splitting does not round the input. Reserve
    enough significand bits for the sum of two dot products of length p.
    The leading product and the first cross terms then accumulate exactly
    in binary64. Combine these before adding smaller terms so cancellation
    exposes the low bits of the original covariate contrasts.
    """
    _, column_exponents = jnp.frexp(jnp.max(jnp.abs(covariates), axis=0))
    scaled_covariates = jnp.ldexp(covariates, -column_exponents)
    scaled_transform = jnp.ldexp(transform, column_exponents[:, None])
    _, output_exponents = jnp.frexp(jnp.max(jnp.abs(scaled_transform), axis=0))
    scaled_transform = jnp.ldexp(scaled_transform, -output_exponents)

    # Require 2 * p * (2**bits)**2 <= 2**53, including a possible carry.
    accumulation_bits = (2 * covariates.shape[1] - 1).bit_length()
    bits = (53 - accumulation_bits) // 2
    left = split_matrix(scaled_covariates, bits)
    right = split_matrix(scaled_transform, bits)
    leading = left.leading @ right.leading
    cross = left.leading @ right.middle + left.middle @ right.leading
    trailing = left.middle @ right.middle + left.leading @ right.remainder + left.remainder @ right.leading
    remaining = left.middle @ right.remainder + left.remainder @ right.middle + left.remainder @ right.remainder
    return ((leading + cross) + trailing) + remaining


def invert_triangular_factor(triangular_factor: jax.Array) -> jax.Array:
    """Build the small right transform shared by every sample."""
    return jax.lax.linalg.triangular_solve(
        triangular_factor,
        jnp.eye(triangular_factor.shape[0], dtype=jnp.float64),
        left_side=True,
        lower=False,
    )


def refine_covariate_basis(
    covariates: jax.Array,
    offsets: jax.Array,
    scales: jax.Array,
    triangular_factor: jax.Array,
) -> jax.Array:
    """Use the first QR as a preconditioner for a second QR in original units.

    The right transform need only be nonsingular and improve conditioning.
    Applying it to the original rows avoids amplifying errors already present
    in the centered, scaled matrix or the first Householder basis.
    """
    transform = invert_triangular_factor(triangular_factor) / scales[:, None]
    transform = transform.at[0].add(-(offsets @ transform))
    preconditioned = apply_basis_change(covariates, transform)
    _, refined_factor = jnp.linalg.qr(preconditioned, mode="reduced")
    # Form Q from the same right transform for each row. Even tiny differences
    # between Householder rows can round to distinct float32 values at a tie.
    return preconditioned @ invert_triangular_factor(refined_factor)
