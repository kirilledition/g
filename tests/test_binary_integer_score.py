"""Exercise binary score accumulation across sample tiles in both delivery formats."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from g import types
from g.compute.regenie2_binary import score, state


def test_binary_integer_score_retains_nonzero_remainder_across_tiles() -> None:
    """Keep opposite tiny scores, an exact zero and a fractional tail in one chunk."""
    width = score.DECODED_SCORE_SAMPLE_TILE_SIZE
    sample_count = 2 * width + 1
    # Isolate the score numerator using two opposite residuals and zero
    # projection coordinates. The first and last tiles cancel exactly.
    residual = np.zeros(sample_count)
    remainder = 2.0**-58
    residual[[0, width, -1]] = [0.5, remainder, -0.5]
    operands = np.zeros((6, sample_count))
    operands[-2:] = [residual, -residual]
    chromosome_state = state.Regenie2MultiBinaryScoreChromosomeState(
        score_right_hand_matrix=jnp.asarray(operands),
        bernoulli_weight=jnp.full((2, sample_count), 0.25, dtype=jnp.float64),
        null_logistic_converged=jnp.ones(2, dtype=jnp.bool_),
    )
    # The second row is the allele reversal of the first. The third row
    # has no carrier in the middle tile. Only the last row is fractional.
    packed = np.zeros((4, sample_count, 2), dtype=np.uint8)
    packed[:, :, 0] = 255
    packed[:, [0, width, -1], :] = [0, 255]
    packed[1, :, 0] = 0
    packed[2, width] = [255, 0]
    packed[3, -1] = [85, 170]
    dosages = 2.0 - (2.0 * packed[:, :, 0] + packed[:, :, 1]) / 255.0
    expected = np.array([4.0 * remainder / 3.0, -4.0 * remainder / 3.0, 0.0], dtype=np.float32)
    for kernel, inputs in (
        (score.compute_multi_binary_score_test_packed8, packed),
        (score.compute_multi_binary_score_test_variant_major, dosages),
    ):
        observed = kernel(chromosome_state, jnp.asarray(inputs), None, 1.0e-8, 1.0e-6, None)
        np.testing.assert_array_equal(
            observed.correction_code, np.full((2, 4), types.BinaryCorrectionCode.SCORE_SUCCESS.value, dtype=np.uint8)
        )
        np.testing.assert_array_equal(observed.beta[:, :3], np.stack([expected, -expected]))
        np.testing.assert_array_equal(np.sign(observed.beta[:, 3]), [1, -1])
