"""Check per-trait denominators from physical Layout 2 missing flags."""

from __future__ import annotations

import struct
import typing
import zlib

import pytest

from tests.tooling import test_variant_panel as fixture
from tooling.benchmark import bgen_counts, variant_panel
from tooling.workbench import profile, trait_samples

if typing.TYPE_CHECKING:
    from pathlib import Path

SAMPLES = tuple(profile.SampleIdentifier("family", f"private_{number}") for number in range(5))
SELECTION = trait_samples.TraitSamples(SAMPLES, {"left": (0, 2, 4), "right": (1, 2, 3), "same": (0, 2, 4)})
ALL_PRESENT = bytes([2] * 5)
ALL_MISSING = bytes([130] * 5)
MIXED = bytes([130, 2, 2, 2, 130])
METADATA = (
    fixture.sized(b"private_snp", 2)
    + fixture.sized(b"private_rsid", 2)
    + fixture.sized(b"22", 2)
    + struct.pack("<IH", 123, 2)
    + fixture.sized(b"AA", 4)
    + fixture.sized(b"T", 4)
)


def probability_block(descriptors: bytes = MIXED, phase: int = 0, bits: int = 8) -> bytes:
    """All stored probabilities are zero, including those of nonmissing calls."""
    return struct.pack("<IHBB", 5, 2, 2, 2) + descriptors + bytes([phase, bits]) + bytes((10 * bits + 7) // 8)


def bgen(*blocks: bytes, compression: profile.BgenCompression = profile.BgenCompression.NONE) -> bytes:
    """Encode one small file with distinct positions and shared RSIDs."""
    flags = 8 | list(profile.BgenCompression).index(compression)
    result = struct.pack("<IIII4sI", 20, 20, len(blocks), 5, b"bgen", flags)
    for position, block in enumerate(blocks, 123):
        if compression is profile.BgenCompression.ZLIB:
            block = struct.pack("<I", len(block)) + zlib.compress(block)
        elif compression is profile.BgenCompression.ZSTANDARD:
            codec = pytest.importorskip("compression.zstd")
            block = struct.pack("<I", len(block)) + codec.compress(block)
        metadata = METADATA.replace(struct.pack("<I", 123), struct.pack("<I", position), 1)
        result += metadata + fixture.sized(block, 4)
    return result


@pytest.mark.parametrize("compression", list(profile.BgenCompression))
@pytest.mark.parametrize(("phase", "bits"), [(0, 8), (0, 16), (0, 32), (1, 1), (1, 13), (1, 32)])
def test_observed_calls_per_trait_and_site(
    tmp_path: Path, compression: profile.BgenCompression, phase: int, bits: int
) -> None:
    path = tmp_path / "private_input.bgen"
    descriptors = [ALL_PRESENT, MIXED, ALL_MISSING, bytes([2, 130, 130, 2, 2])]
    path.write_bytes(bgen(*(probability_block(item, phase, bits) for item in descriptors), compression=compression))
    assert list(bgen_counts.iter_counts(path, SELECTION)) == [
        bgen_counts.CountRow("22\t123\tprivate_rsid\tAA\tT", {"left": 3, "right": 3, "same": 3}),
        bgen_counts.CountRow("22\t124\tprivate_rsid\tAA\tT", {"left": 1, "right": 3, "same": 1}),
        bgen_counts.CountRow("22\t125\tprivate_rsid\tAA\tT", {"left": 0, "right": 0, "same": 0}),
        bgen_counts.CountRow("22\t126\tprivate_rsid\tAA\tT", {"left": 2, "right": 1, "same": 2}),
    ]


@pytest.mark.parametrize("compression", list(profile.BgenCompression))
@pytest.mark.parametrize("bits", [1, 8, 9, 16, 32])
def test_reference_accepts_one_unphased_width_with_missing_calls(
    tmp_path: Path, compression: profile.BgenCompression, bits: int
) -> None:
    path = tmp_path / "source.bgen"
    path.write_bytes(
        bgen(probability_block(bits=bits), probability_block(ALL_MISSING, bits=bits), compression=compression)
    )
    bgen_counts.verify_reference_encoding(path, profile.read_header(path))


@pytest.mark.parametrize(
    ("last", "reason"),
    [
        (probability_block(phase=1), "unphased"),
        (probability_block(bits=16), "probability width"),
        (probability_block(bytes([2, 2, 2, 2, 1])), "diploid"),
    ],
)
def test_reference_checks_the_last_record(tmp_path: Path, last: bytes, reason: str) -> None:
    path = tmp_path / "source.bgen"
    path.write_bytes(bgen(probability_block(), probability_block(), last))
    with pytest.raises(ValueError, match=reason):
        bgen_counts.verify_reference_encoding(path, profile.read_header(path))


def test_selection_can_expose_an_eight_bit_first_record(tmp_path: Path) -> None:
    source = tmp_path / "source.bgen"
    source.write_bytes(bgen(*(probability_block(bits=width) for width in (9, 8, 16))))
    sample = tmp_path / "source.sample"
    sample.write_text("ID_1 ID_2\n0 0\n" + "".join(f"{item.family} {item.individual}\n" for item in SAMPLES))
    keys = tmp_path / "keys.tsv"
    rows = list(bgen_counts.iter_counts(source, SELECTION))
    keys.write_bytes(variant_panel.KEY_HEADER + b"".join((row.key + "\n").encode() for row in rows[1:]))
    variant_panel.build_panel(source, sample, keys, tmp_path / "selected")
    panel = tmp_path / "selected/panel.bgen"
    assert list(bgen_counts.iter_counts(panel, SELECTION)) == rows[1:]
    for path in (source, panel):
        with pytest.raises(ValueError, match="probability width"):
            bgen_counts.verify_reference_encoding(path, profile.read_header(path))


@pytest.mark.parametrize(
    ("offset", "value"),
    [(0, 4), (4, 3), (6, 1), (7, 3), (8, 1), (8, 129), (8, 66), (8, 194), (13, 2), (14, 0), (14, 33), (14, 9)],
    ids=[
        "samples",
        "alleles",
        "minimum",
        "maximum",
        "haploid",
        "missing-haploid",
        "reserved",
        "missing-reserved",
        "phase",
        "zero-bits",
        "wide",
        "size",
    ],
)
def test_check_descriptors_even_outside_selected_mask(tmp_path: Path, offset: int, value: int) -> None:
    payload = bytearray(probability_block())
    payload[offset] = value
    path = tmp_path / "private_input.bgen"
    path.write_bytes(bgen(bytes(payload)))
    selection = trait_samples.TraitSamples(SAMPLES, {"private_trait": (1, 2, 3)})
    with pytest.raises(ValueError) as rejected:
        list(bgen_counts.iter_counts(path, selection))
    assert "private_" not in str(rejected.value)


@pytest.mark.parametrize(
    "source",
    [
        bgen(),
        bgen(probability_block())[:-1],
        bgen(probability_block()) + b"trailing",
        bgen(probability_block()).replace(b"22", b"01", 1),
        bgen(probability_block()).replace(b"private_rsid", b"private_\xffsid", 1),
        bgen(probability_block()).replace(struct.pack("<IH", 123, 2), struct.pack("<IH", 123, 3), 1),
        bgen(probability_block(), compression=profile.BgenCompression.ZLIB)[:-2] + b"\0\0",
        struct.pack("<IIII4sI", 20, 20, 1, 5, b"bgen", 4),
        struct.pack("<IIII4sI", 20, 20, 1, 0, b"bgen", 8),
    ],
    ids=["empty", "truncated", "trailing", "padded", "invalid-id", "multiallelic", "zlib", "layout", "no-samples"],
)
def test_reject_bad_physical_input_without_identifiers(tmp_path: Path, source: bytes) -> None:
    path = tmp_path / "private_input.bgen"
    path.write_bytes(source)
    with pytest.raises(ValueError) as rejected:
        list(bgen_counts.iter_counts(path, SELECTION))
    assert "private_" not in str(rejected.value)


def test_embedded_sample_identity_count_order_and_oriented_keys(tmp_path: Path) -> None:
    path = tmp_path / "private_input.bgen"
    path.write_bytes(fixture.bgen(fixture.FIRST, fixture.SECOND, embedded=fixture.PAIRS))
    samples = tuple(profile.SampleIdentifier("family", value.decode()) for value in fixture.INDIVIDUALS)
    masks: dict[str, tuple[int, ...]] = {"first": (0,), "second": (1,)}
    assert list(bgen_counts.iter_counts(path, trait_samples.TraitSamples(samples, masks))) == [
        bgen_counts.CountRow(key.decode().rstrip(), {"first": 1, "second": 0})
        for key in (fixture.FIRST, fixture.SECOND)
    ]
    for invalid in (samples[::-1], SAMPLES):
        with pytest.raises(ValueError) as rejected:
            list(bgen_counts.iter_counts(path, trait_samples.TraitSamples(invalid, masks)))
        assert "private_" not in str(rejected.value)


@pytest.mark.parametrize("indices", [(), (1, 1), (3, 2), (-1,), (5,), (True,)])
def test_invalid_physical_indices(tmp_path: Path, indices: tuple[int, ...]) -> None:
    path = tmp_path / "private_input.bgen"
    path.write_bytes(bgen(probability_block()))
    with pytest.raises(ValueError):
        list(bgen_counts.iter_counts(path, trait_samples.TraitSamples(SAMPLES, {"private_trait": indices})))


@pytest.mark.parametrize("bound", ["MAX_STORED_BYTES", "MAX_EXPANDED_BYTES", "declared"])
def test_unsupported_lengths_rejected_before_decompression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    def unexpected_decompression(*arguments: object) -> typing.Never:
        pytest.fail("Attempted to decompress an unsupported block.")

    contents = bgen(probability_block(), compression=profile.BgenCompression.ZLIB)
    if bound == "declared":
        offset = 24 + len(METADATA) + 4
        contents = contents[:offset] + struct.pack("<I", 56) + contents[offset + 4 :]
    else:
        monkeypatch.setattr(bgen_counts, bound, 12)
    path = tmp_path / "private_input.bgen"
    path.write_bytes(contents)
    monkeypatch.setattr(profile, "decompress_block", unexpected_decompression)
    with pytest.raises(ValueError, match="bounds"):
        list(bgen_counts.iter_counts(path, SELECTION))


def test_later_corruption_requires_exhausting_the_iterator(tmp_path: Path) -> None:
    path = tmp_path / "private_input.bgen"
    path.write_bytes(bgen(probability_block(), probability_block())[:-1])
    rows = bgen_counts.iter_counts(path, SELECTION)
    assert next(rows).counts == {"left": 1, "right": 3, "same": 1}
    with pytest.raises(ValueError, match="truncated"):
        next(rows)


def test_missing_file_reports_no_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as rejected:
        list(bgen_counts.iter_counts(tmp_path / "private_input.bgen", SELECTION))
    assert "private_" not in str(rejected.value)
