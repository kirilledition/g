"""Check Layout 2 encodings and count observed calls without decoding probabilities."""

from __future__ import annotations

import dataclasses
import os
import struct
import typing

import numpy as np

from tooling.benchmark import variant_panel
from tooling.workbench import profile

if typing.TYPE_CHECKING:
    import collections.abc
    from pathlib import Path

    import numpy.typing as npt

    from tooling.workbench import trait_samples

# Match the default Workbench profiling bounds, including the Zstandard window.
MAX_STORED_BYTES = 64 * 1024 * 1024
MAX_EXPANDED_BYTES = 256 * 1024 * 1024


@dataclasses.dataclass(frozen=True)
class CountRow:
    """One literal REF-first site key and its nonmissing counts by trait."""

    key: str
    counts: dict[str, int]


@dataclasses.dataclass(frozen=True)
class DiploidBlock:
    """Encoding and observed samples from one validated biallelic record."""

    phased: bool
    probability_bits: int
    present: npt.NDArray[np.bool_]


def trait_masks(selection: trait_samples.TraitSamples) -> dict[str, npt.NDArray[np.bool_]]:
    """Build masks once, requiring distinct indices in physical order for each trait."""
    if not selection.indices:
        raise ValueError("Missing trait masks.")
    masks: dict[str, npt.NDArray[np.bool_]] = {}
    sample_count = len(selection.samples)
    for name, indices in selection.indices.items():
        if not indices or any(type(index) is not int or not 0 <= index < sample_count for index in indices):
            raise ValueError("Expected a nonempty mask of valid BGEN sample indices.")
        rows = np.asarray(indices, dtype=np.intp)
        if np.any(rows[1:] <= rows[:-1]):
            raise ValueError("Expected strictly increasing BGEN sample indices.")
        mask = np.zeros(sample_count, dtype=np.bool_)
        mask[rows] = True
        masks[name] = mask
    return masks


def read_diploid_block(
    stream: typing.BinaryIO, header: profile.BgenHeader, extent: profile.VariantBlockExtent
) -> DiploidBlock:
    """Validate the complete diploid block structure after reading the metadata."""
    if extent.allele_count != 2:
        raise ValueError("Expected biallelic BGEN records.")
    sample_count = header.sample_count
    prefix_length = sample_count + 10
    # Both phase encodings store exactly two probabilities per diploid biallelic sample.
    minimum = prefix_length + (2 * sample_count + 7) // 8
    maximum = prefix_length + 8 * sample_count
    if extent.stored_length > MAX_STORED_BYTES or not minimum <= extent.expanded_length <= min(
        maximum, MAX_EXPANDED_BYTES
    ):
        raise ValueError("BGEN block exceeds supported bounds or has an impossible diploid size.")
    payload = profile.decompress_block(
        profile.read_exact(stream, extent.payload_length),
        header.compression,
        extent.expanded_length,
        MAX_EXPANDED_BYTES,
    )
    if struct.unpack_from("<IHBB", payload) != (sample_count, 2, 2, 2):
        raise ValueError("BGEN block has inconsistent sample count, allele count or diploid bounds.")
    phase, bits = payload[prefix_length - 2 : prefix_length]
    if phase not in (0, 1) or not 1 <= bits <= 32:
        raise ValueError("Invalid BGEN phase flag or probability precision.")
    if len(payload) != prefix_length + (2 * sample_count * bits + 7) // 8:
        raise ValueError("BGEN probability length differs from its encoding.")
    descriptors = np.frombuffer(payload, dtype=np.uint8, offset=8, count=sample_count)
    # Only bit 7 (missing) may vary. Bit 6 is reserved, bits 0 through 5 give the ploidy.
    if np.any((descriptors & 0x7F) != 2):
        raise ValueError("Invalid BGEN diploid sample descriptor.")
    return DiploidBlock(bool(phase), bits, descriptors == 2)


def verify_reference_encoding(bgen: Path, header: profile.BgenHeader) -> None:
    """Check the final panel before REGENIE selects a decoder from its first record."""
    if not header.sample_count or not header.variant_count:
        raise ValueError("Expected a nonempty BGEN file.")
    with bgen.open("rb") as stream:
        stream.seek(header.first_variant_offset)
        first_width: int | None = None
        for _ in range(header.variant_count):
            extent = profile.read_variant_extent(stream, header)
            block = read_diploid_block(stream, header, extent)
            if block.phased:
                raise ValueError("Strict comparison requires unphased BGEN records.")
            if first_width is None:
                first_width = block.probability_bits
            elif block.probability_bits != first_width:
                raise ValueError("Strict comparison requires a separate BGEN panel for each probability width.")
        if stream.tell() != header.file_size_bytes:
            raise ValueError("Unexpected trailing BGEN bytes.")


def iter_counts(bgen: Path, selection: trait_samples.TraitSamples) -> collections.abc.Iterator[CountRow]:
    """Stream one row per physical record. Exhaust the iterator to verify end of file."""
    try:
        with bgen.open("rb") as stream:
            header = profile.parse_header(stream, os.fstat(stream.fileno()).st_size)
            if not header.sample_count or not header.variant_count:
                raise ValueError("Expected a nonempty BGEN file.")
            profile.validate_embedded_order(stream, header, selection.samples)
            masks = trait_masks(selection)
            totals = {name: len(indices) for name, indices in selection.indices.items()}
            stream.seek(header.first_variant_offset)
            for _ in range(header.variant_count):
                record = variant_panel.read_key(stream, header, allow_padding=False)
                extent = profile.read_genotype_extent(stream, header, 2)
                present = read_diploid_block(stream, header, extent).present
                counts = (
                    totals.copy()
                    if present.all()
                    else {name: int(np.count_nonzero(mask & present)) for name, mask in masks.items()}
                )
                yield CountRow(record.key, counts)
            if stream.tell() != header.file_size_bytes:
                raise ValueError("Unexpected trailing BGEN bytes.")
    except OSError, UnicodeError:
        raise ValueError("Cannot read BGEN data or decode its site metadata.") from None
