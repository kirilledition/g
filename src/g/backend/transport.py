"""Persistent selections and genotype transfers for native association backends."""

from __future__ import annotations

import dataclasses
import functools
import typing
from dataclasses import dataclass

import jax
import jax.dlpack
import numpy as np
import numpy.typing as npt

from g.backend import contracts, materialization, packed8_cache
from g.compute.common import compressed_genotype, hardcall


def device_genotype_batch_from_decoded(
    decoded_batch: compressed_genotype.DecodedPacked8DeflateBatch,
    *,
    reservation: packed8_cache.CacheEntry | None,
) -> contracts.DeviceGenotypeBatch:
    """Adapt decoded values and private statistics to the compute boundary."""
    return contracts.DeviceGenotypeBatch(
        genotype_values=decoded_batch.packed_probability_pairs_by_variant,
        genotype_mean=decoded_batch.genotype_mean,
        imputed_dosage_square_sum=decoded_batch.imputed_dosage_square_sum,
        sparse_candidate_mask=decoded_batch.sparse_candidate_mask,
        packed8=True,
        borrows_cached_moments=False,
        raw_packed8_statistics=(
            decoded_batch.raw_packed8_statistics if reservation is None or reservation.output_columns is None else None
        ),
        reservation=reservation,
    )


def prepare_compressed_transfer_selection(
    source_sample_count: int | None,
    selected_sample_count: int | None,
    selection_start: int | None,
    selected_sample_indices: npt.NDArray[np.uint32] | None,
) -> contracts.DeviceCompressedTransferSelection | None:
    """Upload one persistent compressed-transfer selection for a group."""
    if source_sample_count is None:
        if selected_sample_count is not None or selection_start is not None or selected_sample_indices is not None:
            raise ValueError("Host transfer requires every compressed selection value to be None.")
        return None
    if selected_sample_count is None:
        raise ValueError("Compressed transfer requires source and selected sample counts.")
    if source_sample_count <= 0 or selected_sample_count <= 0:
        raise ValueError("Compressed source and selected sample counts must be positive.")
    if selection_start is not None and selected_sample_indices is None:
        if selection_start < 0 or selected_sample_count > source_sample_count - selection_start:
            raise ValueError("Contiguous compressed selection exceeds the source sample count.")
        selected_sample_indices = np.empty((0,), dtype=np.uint32)
    elif selection_start is None and selected_sample_indices is not None:
        if selected_sample_indices.ndim != 1 or selected_sample_indices.dtype != np.dtype(np.uint32):
            raise ValueError("Indexed compressed selection requires a one-dimensional uint32 array.")
        if selected_sample_indices.size != selected_sample_count:
            raise ValueError("Indexed compressed selection requires one index per selected sample.")
        selection_start = -1
    else:
        raise ValueError("Compressed selection must be either contiguous or indexed.")
    return contracts.DeviceCompressedTransferSelection(
        selected_sample_indices=jax.device_put(selected_sample_indices, may_alias=False),
        source_sample_count=source_sample_count,
        selected_sample_count=selected_sample_count,
        selection_start=selection_start,
    )


@dataclass(frozen=True, slots=True)
class CompressedUpload:
    """In-flight compressed operands passed through the bounded compute queue.

    Attributes:
        slab: Raw DEFLATE input on the device.
        metadata: Per-row offsets, sizes, checksums and optional physical slots.
        selection: Persistent group selection for this batch.
        compute_variant_count: Number of rows including computation padding.
        reservation: Optional cache entry for the compute worker to fill.
        ready: Whether the device runtime has confirmed all three operands.

    """

    slab: jax.Array
    metadata: jax.Array
    selection: contracts.DeviceCompressedTransferSelection
    compute_variant_count: int
    reservation: packed8_cache.CacheEntry | None = dataclasses.field(init=False, compare=False)
    ready: bool = dataclasses.field(init=False, compare=False)

    def __post_init__(self) -> None:
        """Invalidate both readiness and the original cache key on operand replacement."""
        object.__setattr__(self, "reservation", None)
        object.__setattr__(self, "ready", False)

    @property
    def compact(self) -> bool:
        """Whether linear scoring must restore logical order after scoring physical slots."""
        return self.compute_variant_count < self.metadata.shape[0]

    def wait_until_ready(self) -> None:
        """Wait on the uploaded descriptors before nvCOMP may dereference them."""
        # Rust transfers ownership to the consumer only after a successful
        # wait. A failed wait must never mark the operands usable.
        if not self.ready:
            jax.block_until_ready((self.slab, self.metadata, self.selection.selected_sample_indices))
            object.__setattr__(self, "ready", True)

    def decode(
        self,
        *,
        retain_imputed_dosage_square_sum: bool,
        collect_sparse_candidate_mask: bool,
    ) -> compressed_genotype.DecodedPacked8DeflateBatch:
        """Wait for this batch's uploads before nvCOMP can dereference the descriptors."""
        if self.compact:
            raise ValueError("Compact packed8 uploads must restore logical order before materialization.")
        self.wait_until_ready()
        return compressed_genotype.decode_packed8_deflate_batch(
            compressed_slab=self.slab,
            compressed_metadata=self.metadata,
            selected_sample_indices=self.selection.selected_sample_indices,
            source_sample_count=self.selection.source_sample_count,
            selected_sample_count=self.selection.selected_sample_count,
            selection_start=self.selection.selection_start,
            compute_variant_count=self.compute_variant_count,
            retain_imputed_dosage_square_sum=retain_imputed_dosage_square_sum,
            collect_sparse_candidate_mask=collect_sparse_candidate_mask,
        )


@functools.lru_cache(maxsize=16)
def compile_native_decoder(
    device: jax.Device,
    slab_shape: tuple[int, ...],
    metadata_shape: tuple[int, ...],
    indices_shape: tuple[int, ...],
    *,
    source_sample_count: int,
    selected_sample_count: int,
    selection_start: int,
    compute_variant_count: int,
    retain_imputed_dosage_square_sum: bool,
    collect_sparse_candidate_mask: bool,
) -> jax.stages.Compiled:
    """Compile from uncommitted shapes so DLPack placement cannot change Firth arithmetic."""
    # A DLPack input commits the outputs of an ordinary jit to its device.
    # That changes downstream compilation and can change the score statistics.
    # Cache only executable geometry. Slabs and sample indices stay dynamic.
    with jax.default_device(device):
        return compressed_genotype.decode_packed8_deflate_batch.lower(
            jax.ShapeDtypeStruct(slab_shape, np.uint8),
            jax.ShapeDtypeStruct(metadata_shape, np.uint32),
            jax.ShapeDtypeStruct(indices_shape, np.uint32),
            source_sample_count=source_sample_count,
            selected_sample_count=selected_sample_count,
            selection_start=selection_start,
            compute_variant_count=compute_variant_count,
            retain_imputed_dosage_square_sum=retain_imputed_dosage_square_sum,
            collect_sparse_candidate_mask=collect_sparse_candidate_mask,
        ).compile()


class NativeCompressedUpload(CompressedUpload):
    """An externally allocated slab consumed with the ordinary decoder's output placement."""

    __slots__ = ()

    @typing.override
    def decode(
        self,
        *,
        retain_imputed_dosage_square_sum: bool,
        collect_sparse_candidate_mask: bool,
    ) -> compressed_genotype.DecodedPacked8DeflateBatch:
        """Run the checked native slab through the same packed8 decoder as a JAX upload."""
        self.wait_until_ready()
        indices = self.selection.selected_sample_indices
        device = self.slab.device
        if not isinstance(device, jax.Device) or self.metadata.device != device or indices.device != device:
            raise ValueError("Native packed8 operands must share one device.")
        decoder = compile_native_decoder(
            device,
            self.slab.shape,
            self.metadata.shape,
            indices.shape,
            source_sample_count=self.selection.source_sample_count,
            selected_sample_count=self.selection.selected_sample_count,
            selection_start=self.selection.selection_start,
            compute_variant_count=self.compute_variant_count,
            retain_imputed_dosage_square_sum=retain_imputed_dosage_square_sum,
            collect_sparse_candidate_mask=collect_sparse_candidate_mask,
        )
        decoded: compressed_genotype.DecodedPacked8DeflateBatch = decoder(self.slab, self.metadata, indices)
        if decoded.packed_probability_pairs_by_variant.committed:
            raise RuntimeError("Native packed8 decoding unexpectedly changed output placement.")
        return decoded


@dataclass(frozen=True, slots=True)
class HardcallUpload:
    """Device words for a full-sample batch awaiting two-bit expansion."""

    words: jax.Array
    sample_count: int
    compute_variant_count: int

    def wait_until_ready(self) -> None:
        """Complete the optional Firth upload worker's readiness check."""
        self.words.block_until_ready()


type TransferredGenotypes = contracts.DeviceGenotypeBatch | CompressedUpload | HardcallUpload


class BackendTransport:
    """Shared device transport lifecycle for concrete association backends."""

    # Changing the score width can change binary variance decisions near zero.
    supports_compact_packed8 = False
    borrow_cached_moments = False
    retain_compressed_imputed_dosage_square_sum: bool
    collect_compressed_sparse_candidate_mask: bool

    def __init__(self) -> None:
        """Release incomplete reservations left by an earlier interrupted analysis."""
        packed8_cache.discard_unfinished_transfers()
        self.packed8_validation = packed8_cache.StatisticsValidation(complete=False)

    def transfer_batch(
        self,
        genotype_values: npt.NDArray[np.float32] | npt.NDArray[np.float64] | npt.NDArray[np.uint8],
        genotype_mean: npt.NDArray[np.float32] | npt.NDArray[np.float64],
        imputed_dosage_square_sum: npt.NDArray[np.float64] | None,
        sparse_candidate_mask: npt.NDArray[np.bool_] | None,
    ) -> contracts.DeviceGenotypeBatch:
        """Initiate asynchronous host-to-device transfer for one batch."""
        packed8 = genotype_values.dtype == np.dtype(np.uint8)
        if self.retain_compressed_imputed_dosage_square_sum:
            if not jax.config.x64_enabled:
                raise RuntimeError("Quantitative genotype transfer requires JAX x64.")
            if (
                (not packed8 and genotype_values.dtype != np.float64)
                or genotype_mean.dtype != np.float64
                or (imputed_dosage_square_sum is not None and imputed_dosage_square_sum.dtype != np.float64)
            ):
                raise ValueError("Quantitative dosages and moments require float64 inputs.")
        device_genotype_values = (
            jax.device_put(genotype_values, may_alias=False) if packed8 else jax.device_put(genotype_values)
        )
        return contracts.DeviceGenotypeBatch(
            genotype_values=device_genotype_values,
            genotype_mean=jax.device_put(genotype_mean),
            imputed_dosage_square_sum=(
                None if imputed_dosage_square_sum is None else jax.device_put(imputed_dosage_square_sum)
            ),
            sparse_candidate_mask=(None if sparse_candidate_mask is None else jax.device_put(sparse_candidate_mask)),
            packed8=packed8,
            borrows_cached_moments=False,
            raw_packed8_statistics=None,
            reservation=None,
        )

    def transfer_hardcalls(
        self,
        words: npt.NDArray[np.uint32],
        sample_count: int,
        compute_variant_count: int,
    ) -> HardcallUpload:
        """Transfer two-bit words asynchronously and let the compute worker expand them."""
        if (
            sample_count <= 0
            or words.dtype != np.uint32
            or words.ndim != 2
            or not 0 < words.shape[0] <= compute_variant_count
            or words.shape[1] != (sample_count + hardcall.SAMPLES_PER_WORD - 1) // hardcall.SAMPLES_PER_WORD
        ):
            raise ValueError("Invalid two-bit hardcall batch geometry or dtype.")
        return HardcallUpload(
            words=jax.device_put(words, may_alias=False),
            sample_count=sample_count,
            compute_variant_count=compute_variant_count,
        )

    def reuse_compressed_batch[AssociationState](
        self,
        group_state: contracts.DeviceGroupState[AssociationState],
        index_generation: int,
        variant_start: int,
        logical_variant_count: int,
        compute_variant_count: int,
        slab_size: int,
    ) -> contracts.DeviceGenotypeBatch | None:
        """Resolve a verified native range while its compressed bytes are still on disk."""
        selection = group_state.compressed_transfer_selection
        if selection is None:
            return None
        if self.collect_compressed_sparse_candidate_mask and (cache := packed8_cache.firth_source_cache()) is not None:
            key = cache.source_key(
                selection, index_generation, variant_start, logical_variant_count, compute_variant_count, slab_size
            )
            if key is not None and (source := cache.lookup_source(key)) is not None:
                return self.select_shared_source(group_state, source)
            return None
        entry = packed8_cache.reuse_verified_batch(
            index_generation=index_generation,
            variant_start=variant_start,
            logical_variant_count=logical_variant_count,
            compute_variant_count=compute_variant_count,
            slab_size=slab_size,
            transfer_selection=selection,
        )
        if entry is None or entry.decoded is None:
            return None
        # A padded tail still borrows the moments, but Rust must check its
        # logical prefix and cannot reuse cached output columns.
        reservation = entry if logical_variant_count == compute_variant_count else None
        if self.borrow_cached_moments:
            return contracts.DeviceGenotypeBatch(
                genotype_values=entry.decoded.packed_probability_pairs_by_variant,
                genotype_mean=entry.decoded.genotype_mean,
                imputed_dosage_square_sum=entry.decoded.imputed_dosage_square_sum,
                sparse_candidate_mask=None,
                packed8=True,
                borrows_cached_moments=True,
                raw_packed8_statistics=(
                    entry.decoded.raw_packed8_statistics
                    if reservation is None or reservation.output_columns is None
                    else None
                ),
                reservation=reservation,
            )
        selected = packed8_cache.select_operands(
            entry.decoded,
            retain_imputed_dosage_square_sum=self.retain_compressed_imputed_dosage_square_sum,
            collect_sparse_candidate_mask=self.collect_compressed_sparse_candidate_mask,
        )
        return device_genotype_batch_from_decoded(selected, reservation=reservation)

    def finish_native_upload[AssociationState](
        self,
        group_state: contracts.DeviceGroupState[AssociationState],
        slab: object,
        compressed_metadata: npt.NDArray[np.uint32],
        compute_variant_count: int,
    ) -> CompressedUpload:
        """Import a synchronized Rust slab and confirm all operands before publishing the upload."""
        selection = group_state.compressed_transfer_selection
        if selection is None:
            raise ValueError("Native upload requires a prepared compressed group selection.")
        if (
            compressed_metadata.ndim != 2
            or compressed_metadata.shape[1] not in (3, 4)
            or compressed_metadata.dtype != np.uint32
            or not 0 < compressed_metadata.shape[0] <= compute_variant_count
        ):
            raise ValueError("Invalid native packed8 metadata geometry.")
        metadata = jax.device_put(compressed_metadata, may_alias=False)
        device_slab = jax.dlpack.from_dlpack(slab, copy=False)
        if device_slab.ndim != 1 or device_slab.dtype != np.uint8 or device_slab.size == 0:
            raise ValueError("Native packed8 slabs require a nonempty byte vector.")
        pending = NativeCompressedUpload(
            slab=device_slab,
            metadata=metadata,
            selection=selection,
            compute_variant_count=compute_variant_count,
        )
        pending.wait_until_ready()
        return pending

    def transfer_compressed_batch[AssociationState](
        self,
        group_state: contracts.DeviceGroupState[AssociationState],
        compressed_slab: npt.NDArray[np.uint8],
        compressed_metadata: npt.NDArray[np.uint32],
        compute_variant_count: int,
        index_generation: int | None,
        variant_start: int,
    ) -> TransferredGenotypes:
        """Start both uploads on the producer and leave readiness to the scheduler."""
        selection = group_state.compressed_transfer_selection
        if selection is None:
            raise ValueError("Compressed transfer requires a prepared compressed group selection.")

        def upload(reservation: packed8_cache.CacheEntry | None) -> CompressedUpload:
            pending = CompressedUpload(
                slab=jax.device_put(compressed_slab, may_alias=False),
                metadata=jax.device_put(compressed_metadata, may_alias=False),
                selection=selection,
                compute_variant_count=compute_variant_count,
            )
            if reservation is not None:
                object.__setattr__(pending, "reservation", reservation)
            return pending

        if self.collect_compressed_sparse_candidate_mask and (cache := packed8_cache.firth_source_cache()) is not None:
            if packed8_cache.valid_compressed_input(compressed_slab, compressed_metadata):
                key = cache.source_key(
                    selection,
                    index_generation,
                    variant_start,
                    compressed_metadata.shape[0],
                    compute_variant_count,
                    compressed_slab.size,
                )
                if key is not None and cache.can_retain_source(key):
                    source = self.prepare_shared_source(
                        compressed_slab, compressed_metadata, compute_variant_count, selection.source_sample_count
                    )
                    cache.retain_source(key, source)
                    return self.select_shared_source(group_state, source)
            return upload(None)

        if packed8_cache.cache_active():
            entry = packed8_cache.prepare_cached_batch(
                index_generation=index_generation,
                variant_start=variant_start,
                compressed_slab=compressed_slab,
                compressed_metadata=compressed_metadata,
                transfer_selection=selection,
                compute_variant_count=compute_variant_count,
            )
            if entry is not None:
                if entry.decoded is None:
                    return upload(entry)
                selected = packed8_cache.select_operands(
                    entry.decoded,
                    retain_imputed_dosage_square_sum=self.retain_compressed_imputed_dosage_square_sum,
                    collect_sparse_candidate_mask=self.collect_compressed_sparse_candidate_mask,
                )
                # Promotion has established byte identity. Bind the first set of
                # native columns to this run's verified metadata and success flag.
                if (
                    index_generation is not None
                    and compressed_metadata.shape[0] == compute_variant_count
                    and entry.output_columns is None
                ):
                    entry.validation = self.packed8_validation
                    return device_genotype_batch_from_decoded(selected, reservation=entry)
                return device_genotype_batch_from_decoded(selected, reservation=None)

        # Rust puts unique descriptors first and leaves unused lengths zero.
        # Reject full schedules in O(1). Check every logical slot before
        # narrowing so even nonstandard schedules cannot lose a reference.
        width = compressed_genotype.PACKED8_COMPACT_ROWS
        if (
            self.supports_compact_packed8
            and compute_variant_count == compressed_genotype.PACKED8_LOGICAL_ROWS
            and compressed_metadata.shape == (compute_variant_count, 4)
            and compressed_metadata[width, 1] == 0
            and compressed_metadata[:, 3].max() < width
        ):
            compute_variant_count = width
        return upload(None)

    def resolve_genotypes(self, batch: TransferredGenotypes) -> contracts.DeviceGenotypeBatch:
        """Finish a pending compressed upload before running the association kernel."""
        if isinstance(batch, HardcallUpload):
            decoded = hardcall.decode_hardcalls(
                batch.words,
                sample_count=batch.sample_count,
                compute_variant_count=batch.compute_variant_count,
                retain_imputed_dosage_square_sum=self.retain_compressed_imputed_dosage_square_sum,
                collect_sparse_candidate_mask=self.collect_compressed_sparse_candidate_mask,
            )
            return device_genotype_batch_from_decoded(decoded, reservation=None)
        if isinstance(batch, CompressedUpload):
            if batch.reservation is not None:
                decoded = batch.decode(retain_imputed_dosage_square_sum=True, collect_sparse_candidate_mask=True)
                # Completion predicts resident coverage. Padded rows still
                # require a local check because Rust sees only the logical prefix.
                batch.reservation.fill(decoded, self.packed8_validation)
                selected = packed8_cache.select_operands(
                    decoded,
                    retain_imputed_dosage_square_sum=self.retain_compressed_imputed_dosage_square_sum,
                    collect_sparse_candidate_mask=self.collect_compressed_sparse_candidate_mask,
                )
                return device_genotype_batch_from_decoded(selected, reservation=None)
            decoded = batch.decode(
                retain_imputed_dosage_square_sum=self.retain_compressed_imputed_dosage_square_sum,
                collect_sparse_candidate_mask=self.collect_compressed_sparse_candidate_mask,
            )
            return device_genotype_batch_from_decoded(decoded, reservation=None)
        return batch

    def prepare_shared_source(
        self,
        compressed_slab: npt.NDArray[np.uint8],
        compressed_metadata: npt.NDArray[np.uint32],
        compute_variant_count: int,
        source_sample_count: int,
    ) -> contracts.DeviceSharedSourceBatch:
        """Decode full-source packed pairs while retaining only reusable buffers."""
        if compressed_metadata.ndim != 2 or compressed_metadata.shape[1] not in (3, 4):
            raise ValueError("Shared compressed metadata requires three or four columns per logical variant.")
        logical_variant_count = compressed_metadata.shape[0]
        if source_sample_count <= 0 or not 0 < logical_variant_count <= compute_variant_count:
            raise ValueError("Shared compressed input requires positive, consistent source geometry.")
        device_slab = jax.device_put(compressed_slab, may_alias=False)
        device_metadata = jax.device_put(compressed_metadata, may_alias=False)
        jax.block_until_ready((device_slab, device_metadata))
        decoded_source = compressed_genotype.decode_packed8_deflate_source(
            compressed_slab=device_slab,
            compressed_metadata=device_metadata,
            source_sample_count=source_sample_count,
            compute_variant_count=compute_variant_count,
        )
        return contracts.DeviceSharedSourceBatch(
            packed_probability_pairs_by_variant=decoded_source.packed_probability_pairs_by_variant,
            statuses=decoded_source.statuses,
            logical_variant_count=logical_variant_count,
        )

    def select_shared_source[AssociationState](
        self,
        group_state: contracts.DeviceGroupState[AssociationState],
        source: contracts.DeviceSharedSourceBatch,
    ) -> contracts.DeviceGenotypeBatch:
        """Select one group without donating or mutating the shared source."""
        transfer_selection = group_state.compressed_transfer_selection
        if transfer_selection is None:
            raise ValueError("Shared source selection requires a prepared compressed group selection.")
        if transfer_selection.source_sample_count != source.packed_probability_pairs_by_variant.shape[1]:
            raise ValueError("Shared source sample count differs from the prepared group selection.")
        decoded_batch = compressed_genotype.select_shared_packed8_batch(
            packed_probability_pairs_by_variant=source.packed_probability_pairs_by_variant,
            source_statuses=source.statuses,
            selected_sample_indices=transfer_selection.selected_sample_indices,
            logical_variant_count=source.logical_variant_count,
            selected_sample_count=transfer_selection.selected_sample_count,
            selection_start=transfer_selection.selection_start,
            retain_imputed_dosage_square_sum=self.retain_compressed_imputed_dosage_square_sum,
            collect_sparse_candidate_mask=self.collect_compressed_sparse_candidate_mask,
        )
        return device_genotype_batch_from_decoded(decoded_batch, reservation=None)

    materialize_batch = staticmethod(materialization.materialize_batch)
