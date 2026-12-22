"""Select logical outputs and materialize one combined device payload."""

from __future__ import annotations

import dataclasses
import functools
import typing

import jax
import jax.numpy as jnp

if typing.TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from g.backend import contracts


@functools.partial(jax.jit, static_argnames=("logical_variant_count",))
def select_partial_batch(
    device_result: contracts.DeviceAssociationBatch,
    active_trait_indices: jax.Array | None,
    logical_variant_count: int,
) -> contracts.DeviceAssociationBatch:
    """Select resumed traits and trim the padded tail in one device dispatch."""

    def select_values(values: jax.Array) -> jax.Array:
        selected = values if active_trait_indices is None else jnp.take(values, active_trait_indices, axis=0)
        return selected[:, :logical_variant_count]

    association = device_result.association
    correction_code = association.correction_code
    selected_association = dataclasses.replace(
        association,
        beta=select_values(association.beta).astype(jnp.float32),
        standard_error=select_values(association.standard_error).astype(jnp.float32),
        chi_squared=select_values(association.chi_squared).astype(jnp.float32),
        log10_p_value=select_values(association.log10_p_value).astype(jnp.float32),
        correction_code=None if correction_code is None else select_values(correction_code).astype(jnp.uint8),
    )
    statistics = device_result.raw_packed8_statistics
    if statistics is not None and logical_variant_count != statistics.statuses.shape[0]:
        statistics = dataclasses.replace(
            statistics,
            dosage_sums=statistics.dosage_sums[:logical_variant_count],
            dosage_square_sums=statistics.dosage_square_sums[:logical_variant_count],
            statuses=statistics.statuses[:logical_variant_count],
        )
    return dataclasses.replace(device_result, association=selected_association, raw_packed8_statistics=statistics)


def materialize_batch(
    device_result: contracts.DeviceAssociationBatch,
    active_trait_indices: npt.NDArray[np.int32] | None,
    logical_variant_count: int,
) -> contracts.HostMaterializedAssociationBatch:
    """Transfer one result tree and validate the full candidate count on the host."""
    if active_trait_indices is not None or logical_variant_count != device_result.association.beta.shape[1]:
        device_result = select_partial_batch(
            device_result,
            None if active_trait_indices is None else jnp.asarray(active_trait_indices, dtype=jnp.int32),
            logical_variant_count,
        )
    materialized_batch = jax.device_get(device_result)
    materialized_firth_candidate_count = materialized_batch.firth_candidate_count
    materialized_firth_candidate_capacity = materialized_batch.firth_candidate_capacity
    if (materialized_firth_candidate_count is None) != (materialized_firth_candidate_capacity is None):
        raise ValueError("Firth candidate count and capacity must be materialized together.")
    if materialized_firth_candidate_count is not None and materialized_firth_candidate_capacity is not None:
        host_firth_candidate_count = int(materialized_firth_candidate_count)
        if host_firth_candidate_count > materialized_firth_candidate_capacity:
            message = (
                f"Aggregate Firth candidate count {host_firth_candidate_count} exceeded the static aggregate "
                f"capacity of {materialized_firth_candidate_capacity}. Increase [compute] firth_candidate_capacity "
                "(the per-trait capacity scaling value) and rerun."
            )
            raise ValueError(message)
    return materialized_batch
