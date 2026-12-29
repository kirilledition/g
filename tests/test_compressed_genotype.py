"""CPU-safe unit tests and an opt-in CUDA regression for compressed packed8 decoding."""

from __future__ import annotations

import os
import struct
import typing
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

import tests.numerical
from g.compute.common import compressed_genotype, genotype

type Packed8ForeignOutputs = tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]
type Packed8MomentsForeignOutputs = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


class Packed8ForeignCall(typing.Protocol):
    """Callable returned by the JAX FFI constructor in these tests."""

    def __call__(
        self,
        compressed_slab: jax.Array,
        compressed_metadata: jax.Array,
        selected_sample_indices: jax.Array,
        *,
        source_sample_count: int,
        selection_start: int,
    ) -> Packed8ForeignOutputs | Packed8MomentsForeignOutputs:
        """Return deterministic native outputs for one abstract FFI call."""


def build_foreign_outputs() -> Packed8ForeignOutputs:
    """Build exact output values spanning sparse-mask decision branches."""
    packed_probability_pairs = jnp.zeros((4, 100, 2), dtype=jnp.uint8)
    packed_probability_pairs = packed_probability_pairs.at[:, :2, :].set(
        jnp.asarray(
            [
                [[255, 0], [0, 255]],
                [[0, 0], [255, 0]],
                [[64, 127], [127, 64]],
                [[0, 255], [255, 0]],
            ],
            dtype=jnp.uint8,
        )
    )
    return (
        packed_probability_pairs,
        jnp.asarray([1_000, 50_000, 1_000, 12_750], dtype=jnp.uint64),
        jnp.asarray([65_025, 130_050, 32_512, 0], dtype=jnp.uint64),
        jnp.asarray([60, 2, 40, 60], dtype=jnp.uint32),
        jnp.asarray([2, 60, 1, 1], dtype=jnp.uint32),
        jnp.asarray([0, 1, 2, 7], dtype=jnp.uint32),
    )


def build_compressed_slab() -> npt.NDArray[np.uint8]:
    """Build one deterministic slab spanning four logical members."""
    return np.arange(12, dtype=np.uint8)


def build_compressed_metadata() -> npt.NDArray[np.uint32]:
    """Build production-shaped rows of offset, size, and Adler checksum."""
    return np.asarray(
        [
            [0, 3, 11],
            [3, 2, 12],
            [5, 4, 13],
            [9, 3, 14],
        ],
        dtype=np.uint32,
    )


def install_fake_packed8_ffi(
    monkeypatch: pytest.MonkeyPatch,
    *,
    expected_selected_sample_indices: npt.NDArray[np.uint32],
    expected_selection_start: int,
    expect_sparse_counts: bool = True,
) -> None:
    """Replace only the external JAX FFI boundary with deterministic outputs."""
    expected_outputs = build_foreign_outputs()

    def fake_ffi_call(
        target_name: str,
        result_shape_dtypes: tuple[jax.ShapeDtypeStruct, ...],
    ) -> Packed8ForeignCall:
        if expect_sparse_counts:
            assert target_name == "g.bgen.packed8_deflate.v2"
            outputs = expected_outputs
        else:
            assert target_name == "g.bgen.packed8_moments_deflate.v1"
            outputs = (expected_outputs[0], expected_outputs[1], expected_outputs[2], expected_outputs[5])
        assert tuple(output.shape for output in result_shape_dtypes) == tuple(output.shape for output in outputs)
        assert tuple(output.dtype for output in result_shape_dtypes) == tuple(output.dtype for output in outputs)

        def foreign_call(
            compressed_slab: jax.Array,
            compressed_metadata: jax.Array,
            selected_sample_indices: jax.Array,
            *,
            source_sample_count: int,
            selection_start: int,
        ) -> Packed8ForeignOutputs | Packed8MomentsForeignOutputs:
            assert compressed_slab.shape == (12,)
            assert compressed_slab.dtype == jnp.uint8
            assert compressed_metadata.shape == (4, 3)
            assert compressed_metadata.dtype == jnp.uint32
            assert selected_sample_indices.shape == expected_selected_sample_indices.shape
            assert selected_sample_indices.dtype == jnp.uint32
            np.testing.assert_array_equal(np.asarray(compressed_slab), build_compressed_slab())
            np.testing.assert_array_equal(
                np.asarray(compressed_metadata),
                build_compressed_metadata(),
            )
            np.testing.assert_array_equal(
                np.asarray(selected_sample_indices),
                expected_selected_sample_indices,
            )
            assert source_sample_count == 120
            assert selection_start == expected_selection_start
            return outputs

        return foreign_call

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)


def test_compiled_linear_dosage_preserves_every_packed8_numerator() -> None:
    """Match binary64 division bit for bit across the entire pair of input bytes."""
    byte_values = np.arange(256, dtype=np.uint8)
    pairs = np.stack(np.meshgrid(byte_values, byte_values, indexing="ij"), axis=-1)
    decoded = jax.jit(genotype.decode_packed8_linear_dosage)(jnp.asarray(pairs))
    expected = (510 - 2 * pairs[:, :, 0].astype(np.int32) - pairs[:, :, 1]).astype(np.float64) / 255
    np.testing.assert_array_equal(np.asarray(decoded).view(np.uint64), expected.view(np.uint64), strict=True)


def test_linear_dosage_rejects_disabled_double_precision() -> None:
    """Prevent silent truncation of the dosage table in an FP32 process."""
    with jax.enable_x64(new_val=False), pytest.raises(RuntimeError, match="require JAX x64"):
        genotype.decode_packed8_linear_dosage(jnp.zeros((1, 1, 2), dtype=jnp.uint8))


@pytest.mark.parametrize(
    ("retain_square_sum", "collect_sparse_mask"),
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_decode_packed8_deflate_batch_derives_optional_outputs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    retain_square_sum: bool,
    collect_sparse_mask: bool,
) -> None:
    """Derive floating moments and exact REGENIE sparse decisions from native counts."""
    install_fake_packed8_ffi(
        monkeypatch,
        expected_selected_sample_indices=np.arange(100, dtype=np.uint32),
        expected_selection_start=-1,
        expect_sparse_counts=collect_sparse_mask,
    )

    with jax.disable_jit():
        observed = compressed_genotype.decode_packed8_deflate_batch(
            compressed_slab=jnp.asarray(build_compressed_slab()),
            compressed_metadata=jnp.asarray(build_compressed_metadata()),
            selected_sample_indices=jnp.arange(100, dtype=jnp.uint32),
            source_sample_count=120,
            selected_sample_count=100,
            selection_start=-1,
            compute_variant_count=4,
            retain_imputed_dosage_square_sum=retain_square_sum,
            collect_sparse_candidate_mask=collect_sparse_mask,
        )

    expected_outputs = build_foreign_outputs()
    expected_genotype_mean = np.asarray(expected_outputs[1], dtype=np.float64) / 255 / 100
    if not retain_square_sum:
        expected_genotype_mean = expected_genotype_mean.astype(np.float32)
    assert observed.packed_probability_pairs_by_variant.shape == (4, 100, 2)
    assert observed.packed_probability_pairs_by_variant.dtype == jnp.uint8
    assert observed.genotype_mean.shape == (4,)
    assert observed.genotype_mean.dtype == expected_genotype_mean.dtype
    np.testing.assert_array_equal(
        np.asarray(observed.packed_probability_pairs_by_variant),
        np.asarray(expected_outputs[0]),
    )
    tests.numerical.assert_absolute_difference_less_than(
        observed.genotype_mean,
        expected_genotype_mean,
        1.0e-7,
    )
    np.testing.assert_array_equal(
        np.asarray(observed.raw_packed8_statistics.dosage_sums),
        np.asarray([1_000, 50_000, 1_000, 12_750], dtype=np.uint64),
    )
    assert observed.raw_packed8_statistics.dosage_sums.dtype == jnp.uint64
    np.testing.assert_array_equal(
        np.asarray(observed.raw_packed8_statistics.dosage_square_sums),
        np.asarray([65_025, 130_050, 32_512, 0], dtype=np.uint64),
    )
    assert observed.raw_packed8_statistics.dosage_square_sums.dtype == jnp.uint64
    np.testing.assert_array_equal(
        np.asarray(observed.raw_packed8_statistics.statuses),
        np.asarray([0, 1, 2, 7], dtype=np.uint32),
    )
    assert observed.raw_packed8_statistics.statuses.dtype == jnp.uint32
    assert observed.raw_packed8_statistics.selected_sample_count == 100

    if retain_square_sum:
        assert observed.imputed_dosage_square_sum is not None
        assert observed.imputed_dosage_square_sum.dtype == jnp.float64
        tests.numerical.assert_absolute_difference_less_than(
            observed.imputed_dosage_square_sum,
            np.asarray([1.0, 2.0, 32_512.0 / 65_025.0, 0.0], dtype=np.float64),
            1.0e-7,
        )
    else:
        assert observed.imputed_dosage_square_sum is None

    if collect_sparse_mask:
        assert observed.sparse_candidate_mask is not None
        assert observed.sparse_candidate_mask.dtype == jnp.bool_
        np.testing.assert_array_equal(
            np.asarray(observed.sparse_candidate_mask),
            np.asarray([True, True, False, False]),
        )
    else:
        assert observed.sparse_candidate_mask is None


@pytest.mark.parametrize("disable_jit", [False, True])
def test_large_packed8_cohort_moments_preserve_float64_arithmetic(
    monkeypatch: pytest.MonkeyPatch,
    *,
    disable_jit: bool,
) -> None:
    """Preserve rare, reversed, monomorphic, and fractional dosage moments."""
    sample_count = 500_000
    raw_sums = np.asarray([255, 254_999_745, 255_000_000, 55_000_000], dtype=np.uint64)
    raw_square_sums = np.asarray([65_025, 130_049_804_925, 130_050_000_000, 6_050_000_000], dtype=np.uint64)

    def fake_ffi_call(
        target_name: str,
        result_shape_dtypes: tuple[jax.ShapeDtypeStruct, ...],
    ) -> Packed8ForeignCall:
        assert target_name == "g.bgen.packed8_moments_deflate.v1"
        assert len(result_shape_dtypes) == 4
        assert result_shape_dtypes[0].shape == (4, sample_count, 2)

        def foreign_call(
            compressed_slab: jax.Array,
            compressed_metadata: jax.Array,
            selected_sample_indices: jax.Array,
            *,
            source_sample_count: int,
            selection_start: int,
        ) -> Packed8MomentsForeignOutputs:
            assert source_sample_count == sample_count
            assert selection_start == 0
            return (
                jnp.zeros((4, sample_count, 2), dtype=jnp.uint8),
                jnp.asarray(raw_sums),
                jnp.asarray(raw_square_sums),
                jnp.zeros(4, dtype=jnp.uint32),
            )

        return foreign_call

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    with jax.disable_jit(disable=disable_jit):
        observed = compressed_genotype.decode_packed8_deflate_batch(
            compressed_slab=jnp.zeros(1, dtype=jnp.uint8),
            compressed_metadata=jnp.zeros((4, 3), dtype=jnp.uint32),
            selected_sample_indices=jnp.zeros(0, dtype=jnp.uint32),
            source_sample_count=sample_count,
            selected_sample_count=sample_count,
            selection_start=0,
            compute_variant_count=4,
            retain_imputed_dosage_square_sum=True,
            collect_sparse_candidate_mask=False,
        )

    # Independent mathematical dosages: one heterozygote in either allele
    # orientation, all dosage-two calls, and repeated dosage 110/255.
    expected_mean = np.asarray(
        [1.0 / sample_count, 2.0 - 1.0 / sample_count, 2.0, sample_count * 110.0 / 255.0 / sample_count],
        dtype=np.float64,
    )
    expected_square_sum = np.asarray(
        [1.0, 4.0 * (sample_count - 1) + 1.0, 4.0 * sample_count, sample_count * 110**2 / 255**2],
        dtype=np.float64,
    )
    assert observed.genotype_mean.dtype == jnp.float64
    assert observed.imputed_dosage_square_sum is not None
    assert observed.imputed_dosage_square_sum.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(observed.genotype_mean), expected_mean)
    np.testing.assert_array_equal(np.asarray(observed.imputed_dosage_square_sum), expected_square_sum)


def test_source_decode_returns_only_validated_pairs_and_statuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep reusable source decoding independent of discarded group statistics."""
    expected_pairs = jnp.asarray([[[255, 0], [0, 255]], [[255, 0], [255, 0]]], dtype=jnp.uint8)
    expected_statuses = jnp.asarray([512, 0], dtype=jnp.uint32)

    class SourceForeignCall(typing.Protocol):
        """Source-only typed FFI call contract."""

        def __call__(
            self,
            compressed_slab: jax.Array,
            compressed_metadata: jax.Array,
            *,
            source_sample_count: int,
        ) -> tuple[jax.Array, jax.Array]:
            """Return pairs and unchanged native status bits."""

    def fake_ffi_call(
        target_name: str,
        result_shape_dtypes: tuple[jax.ShapeDtypeStruct, ...],
    ) -> SourceForeignCall:
        assert target_name == "g.bgen.packed8_source_deflate.v1"
        assert tuple(output.shape for output in result_shape_dtypes) == ((2, 2, 2), (2,))
        assert tuple(output.dtype for output in result_shape_dtypes) == (np.dtype(np.uint8), np.dtype(np.uint32))

        def foreign_call(
            compressed_slab: jax.Array,
            compressed_metadata: jax.Array,
            *,
            source_sample_count: int,
        ) -> tuple[jax.Array, jax.Array]:
            assert compressed_slab.shape == (12,)
            assert compressed_metadata.shape == (1, 3)
            assert source_sample_count == 2
            return expected_pairs, expected_statuses

        return foreign_call

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    with jax.disable_jit():
        observed = compressed_genotype.decode_packed8_deflate_source(
            compressed_slab=jnp.zeros(12, dtype=jnp.uint8),
            compressed_metadata=jnp.zeros((1, 3), dtype=jnp.uint32),
            source_sample_count=2,
            compute_variant_count=2,
        )
    np.testing.assert_array_equal(np.asarray(observed.packed_probability_pairs_by_variant), np.asarray(expected_pairs))
    np.testing.assert_array_equal(np.asarray(observed.statuses), np.asarray(expected_statuses))


def test_source_decode_abstract_evaluation_exposes_no_statistic_buffers() -> None:
    """Only the reusable source buffers cross the opaque FFI boundary."""
    observed = jax.eval_shape(
        lambda compressed_slab, compressed_metadata: compressed_genotype.decode_packed8_deflate_source(
            compressed_slab,
            compressed_metadata,
            source_sample_count=17,
            compute_variant_count=4,
        ),
        jax.ShapeDtypeStruct((128,), np.uint8),
        jax.ShapeDtypeStruct((3, 3), np.uint32),
    )
    assert observed.packed_probability_pairs_by_variant.shape == (4, 17, 2)
    assert observed.packed_probability_pairs_by_variant.dtype == np.dtype(np.uint8)
    assert observed.statuses.shape == (4,)
    assert observed.statuses.dtype == np.dtype(np.uint32)


@pytest.mark.skipif(
    os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_PACKED8") != "1",
    reason="Run after a native packed8 GPU scan registers the CUDA FFI targets in this process.",
)
@pytest.mark.parametrize("malformed_ploidy", [False, True])
def test_scheduled_packed8_preserves_logical_rows_and_isolates_invalid_mappings(*, malformed_ploidy: bool) -> None:
    """Keep checksums independent when multiple logical rows share one physical member."""
    physical_pairs = np.asarray(
        [
            [[0, 0]] * 4,
            [[0, 255]] * 4,
            [[255, 0], [0, 255], [0, 0], [64, 127]],
            [[10, 30]] * 4,
            [[40, 50]] * 4,
            [[90, 10]] * 4,
        ],
        dtype=np.uint8,
    )
    variant_count, sample_count, _ = physical_pairs.shape
    header = struct.pack("<IHBB", sample_count, 2, 2, 2) + bytes([2]) * sample_count + bytes([0, 8])
    slab = bytearray()
    metadata = np.zeros((variant_count, 4), dtype=np.uint32)
    checksums = np.empty(variant_count, dtype=np.uint32)
    for physical_index, pairs in enumerate(physical_pairs):
        source = header + pairs.tobytes()
        if malformed_ploidy and physical_index == 2:
            # Include both signs of the correction to the diploid checksum.
            source = source[:8] + bytes([1, 3, 0, 255]) + source[8 + sample_count :]
        member = zlib.compress(source, wbits=-15)
        metadata[physical_index, :2] = [len(slab), len(member)]
        checksums[physical_index] = zlib.adler32(source)
        slab.extend(member)
        slab.extend(bytes(-len(slab) % 4))

    # The last two slots use the empty fallback stream, just as in a pooled batch.
    metadata[4:, :2] = 0
    # Logical rows 0, 2, and 3 alias physical row 2. Only row 2 has a bad checksum.
    # Logical row 4 targets an unused slot and row 5 points past the physical buffer.
    metadata[:, 3] = [2, 0, 2, 2, 4, variant_count]
    metadata[:-1, 2] = checksums[metadata[:-1, 3]]
    metadata[2, 2] ^= np.uint32(1)
    expected_statuses = np.asarray([0, 0, 512, 0, 2048, 2048, 0, 0], dtype=np.uint32)
    if malformed_ploidy:
        expected_statuses[[0, 2, 3]] |= np.uint32(32)
    compute_variant_count = len(expected_statuses)
    expected_pairs = np.empty((compute_variant_count, sample_count, 2), dtype=np.uint8)
    expected_pairs[:4] = physical_pairs[[2, 0, 2, 2]]
    expected_pairs[4:] = [255, 0]
    assert_scheduled_packed8_outputs(bytes(slab), metadata, expected_pairs, expected_statuses)


@pytest.mark.skipif(
    os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_PACKED8") != "1",
    reason="Run after a native packed8 GPU scan registers the CUDA FFI targets in this process.",
)
def test_scheduled_packed8_preserves_rows_across_inflate_split() -> None:
    """Check both sides of the 4,096-member split in a full scheduled batch."""
    variant_count = 16_384
    split = 4_096
    sample_count = 8
    slab = bytearray()
    metadata = np.zeros((variant_count, 4), dtype=np.uint32)
    physical_pairs = np.empty((variant_count, sample_count, 2), dtype=np.uint8)
    physical_checksums = np.empty(variant_count, dtype=np.uint32)
    physical_statuses = np.zeros(variant_count, dtype=np.uint32)

    def install_member(
        slots: int | slice,
        pair: tuple[int, int],
        *,
        first_ploidy: int = 2,
        short: bool = False,
    ) -> None:
        """Share a valid compressed member across physical slots with independent output buffers."""
        header = struct.pack("<IHBB", sample_count, 2, 2, 2)
        ploidy = bytes([first_ploidy]) + bytes([2]) * (sample_count - 1)
        row = header + ploidy + bytes([0, 8]) + bytes(pair) * sample_count
        if short:
            row = row[:-1]
        member = zlib.compress(row, wbits=-15)
        metadata[slots, :2] = [len(slab), len(member)]
        physical_checksums[slots] = zlib.adler32(row)
        physical_pairs[slots] = pair
        if first_ploidy != 2:
            physical_statuses[slots] = 32
        if short:
            physical_statuses[slots] = 2
            physical_pairs[slots] = [255, 0]
        slab.extend(member)
        slab.extend(bytes(-len(slab) % 4))

    install_member(slice(0, split), (0, 255))
    install_member(slice(split, None), (0, 0))
    install_member(split - 2, (128, 55), first_ploidy=1)
    install_member(split - 1, (255, 0))
    install_member(split, (35, 90))
    install_member(split + 1, (60, 40), first_ploidy=3)
    # Valid raw DEFLATE with a short result catches an unshifted actual_sizes pointer.
    install_member(split + 2, (102, 34), short=True)

    # Nonempty descriptors starting past the slab must never reach nvCOMP.
    invalid_slots = [split - 3, split + 3]
    metadata[invalid_slots, 0] = len(slab)
    physical_statuses[invalid_slots] = 2048
    physical_pairs[invalid_slots] = [255, 0]

    # Alias the boundary rows across the split. Only the aliases have bad checksums.
    physical_indices = np.arange(variant_count, dtype=np.uint32)
    aliases = [0, 1, variant_count - 2, variant_count - 1]
    physical_indices[aliases] = [split, split + 1, split - 1, split - 2]
    # Move the displaced rows so only the four trailing physical slots are empty.
    physical_indices[-4:-2] = [0, 1]
    metadata[-4:, :2] = 0
    metadata[:, 3] = physical_indices
    metadata[:, 2] = physical_checksums[physical_indices]
    metadata[aliases, 2] ^= np.uint32(1)
    expected_statuses = physical_statuses[physical_indices]
    expected_statuses[aliases] |= np.uint32(512)
    assert_scheduled_packed8_outputs(bytes(slab), metadata, physical_pairs[physical_indices], expected_statuses)

    # Reach the compact limit exactly, retaining the cross-split aliases and
    # distinct checksums. One corrupt reference points just past that limit.
    width = compressed_genotype.PACKED8_COMPACT_ROWS
    physical_indices[width:-4] %= width
    metadata[width:, :2] = 0
    metadata[:, 3] = physical_indices
    metadata[:, 2] = physical_checksums[physical_indices]
    metadata[aliases, 2] ^= np.uint32(1)
    expected_statuses = physical_statuses[physical_indices]
    expected_statuses[aliases] |= np.uint32(512)
    metadata[width, 3] = width
    expected_statuses[width] = 2048
    device_slab, device_metadata = jax.block_until_ready(
        (jnp.asarray(np.frombuffer(bytes(slab), dtype=np.uint8)), jnp.asarray(metadata))
    )
    compact = compressed_genotype.decode_packed8_deflate_batch(
        device_slab,
        device_metadata,
        jnp.empty(0, dtype=jnp.uint32),
        source_sample_count=sample_count,
        selected_sample_count=sample_count,
        selection_start=0,
        compute_variant_count=width,
        retain_imputed_dosage_square_sum=True,
        collect_sparse_candidate_mask=False,
    )
    pairs = physical_pairs[:width]
    dosage = 510 - 2 * pairs[:, :, 0].astype(np.uint64) - pairs[:, :, 1].astype(np.uint64)
    statistics = compact.raw_packed8_statistics
    np.testing.assert_array_equal(np.asarray(statistics.statuses), expected_statuses, strict=True)
    np.testing.assert_array_equal(np.asarray(compact.packed_probability_pairs_by_variant), pairs, strict=True)
    np.testing.assert_array_equal(np.asarray(statistics.dosage_sums), dosage.sum(axis=1), strict=True)
    np.testing.assert_array_equal(np.asarray(statistics.dosage_square_sums), (dosage * dosage).sum(axis=1), strict=True)


def assert_scheduled_packed8_outputs(
    slab: bytes,
    metadata: npt.NDArray[np.uint32],
    expected_pairs: npt.NDArray[np.uint8],
    expected_statuses: npt.NDArray[np.uint32],
) -> None:
    """Compare all three finalizer signatures with the logical CPU reference."""
    compute_variant_count, sample_count, _ = expected_pairs.shape
    dosage = 510 - 2 * expected_pairs[:, :, 0].astype(np.uint64) - expected_pairs[:, :, 1].astype(np.uint64)

    device_slab, device_metadata = jax.block_until_ready(
        (jnp.asarray(np.frombuffer(slab, dtype=np.uint8)), jnp.asarray(metadata))
    )
    decoded_source = compressed_genotype.decode_packed8_deflate_source(
        device_slab,
        device_metadata,
        source_sample_count=sample_count,
        compute_variant_count=compute_variant_count,
    )
    np.testing.assert_array_equal(np.asarray(decoded_source.statuses), expected_statuses, strict=True)
    np.testing.assert_array_equal(
        np.asarray(decoded_source.packed_probability_pairs_by_variant), expected_pairs, strict=True
    )
    for collect_sparse_mask in (False, True):
        decoded = compressed_genotype.decode_packed8_deflate_batch(
            device_slab,
            device_metadata,
            jnp.empty(0, dtype=jnp.uint32),
            source_sample_count=sample_count,
            selected_sample_count=sample_count,
            selection_start=0,
            compute_variant_count=compute_variant_count,
            retain_imputed_dosage_square_sum=True,
            collect_sparse_candidate_mask=collect_sparse_mask,
        )
        statistics = decoded.raw_packed8_statistics
        np.testing.assert_array_equal(np.asarray(statistics.statuses), expected_statuses, strict=True)
        np.testing.assert_array_equal(
            np.asarray(decoded.packed_probability_pairs_by_variant), expected_pairs, strict=True
        )
        np.testing.assert_array_equal(np.asarray(statistics.dosage_sums), dosage.sum(axis=1), strict=True)
        np.testing.assert_array_equal(
            np.asarray(statistics.dosage_square_sums), (dosage * dosage).sum(axis=1), strict=True
        )
        if collect_sparse_mask:
            # In both fixtures the minor allele count is below 50 for every row.
            flip = dosage.sum(axis=1) > 255 * sample_count
            zero_counts = np.where(flip, (dosage >= 383).sum(axis=1), (dosage == 0).sum(axis=1))
            expected_sparse = (zero_counts * 2 >= sample_count) & ((expected_statuses & (1 | 2 | 2048)) == 0)
            expected_sparse[metadata.shape[0] :] = False
            np.testing.assert_array_equal(np.asarray(decoded.sparse_candidate_mask), expected_sparse, strict=True)
        else:
            assert decoded.sparse_candidate_mask is None
