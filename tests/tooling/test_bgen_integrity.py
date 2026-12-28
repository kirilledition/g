"""Check BGEN header and record boundaries with synthetic, identifier-free reports."""

from __future__ import annotations

import struct
import typing

import pytest

from tooling.workbench import demo, profile

if typing.TYPE_CHECKING:
    from pathlib import Path


def empty_bgen_with_sample_block(identifier_fields: bytes) -> bytes:
    """Declare two samples with padding outside the sample block."""
    sample_block = struct.pack("<II", 8 + len(identifier_fields), 2) + identifier_fields
    padding = b"\x00\x00"
    first_variant_offset = 20 + len(sample_block) + len(padding)
    header = struct.pack("<IIII4sI", first_variant_offset, 20, 0, 2, b"bgen", (1 << 31) | 8)
    return header + sample_block + padding


@pytest.mark.parametrize(
    ("identifier_fields", "message"),
    [
        (b"\x00\x00\x01", "cannot fit"),
        (b"\x06\x00secret\x01\x00", "exceeds"),
        (b"\x08\x00secret\x00\x00", "exceeds"),
        (b"\x00\x00\x00\x00secret", "trailing"),
    ],
)
def test_embedded_identifiers_cannot_borrow_padding_or_leave_bytes(
    tmp_path: Path, identifier_fields: bytes, message: str
) -> None:
    path = tmp_path / "embedded.bgen"
    path.write_bytes(empty_bgen_with_sample_block(identifier_fields))
    with pytest.raises(profile.BgenProfileError, match=message) as exception:
        profile.read_header(path)
    assert "secret" not in str(exception.value)
    with pytest.raises(profile.BgenProfileError, match=message):
        profile.validate_record_boundaries(path)
    with pytest.raises(profile.BgenProfileError, match=message):
        profile.profile_bgen(path, 1)


def test_opaque_embedded_identifiers_and_padding_are_valid(tmp_path: Path) -> None:
    path = tmp_path / "opaque.bgen"
    path.write_bytes(empty_bgen_with_sample_block(b"\x00\x00\x02\x00\x00\xff"))
    header = profile.validate_record_boundaries(path)
    assert header.embedded_samples
    assert header.sample_count == 2
    assert header.first_variant_offset == path.stat().st_size
    assert profile.profile_bgen(path, 1).decode_route is profile.DecodeRoute.NO_RECORDS


@pytest.mark.parametrize(("declared_count", "message"), [(0, "trailing"), (1, "trailing"), (3, "truncated")])
def test_declared_count_must_account_for_both_records(tmp_path: Path, declared_count: int, message: str) -> None:
    path = tmp_path / "two-records.bgen"
    header = struct.pack("<IIII4sI", 20, 20, declared_count, demo.SAMPLE_COUNT, b"bgen", 9)
    path.write_bytes(header + demo.encode_variant(1) + demo.encode_variant(2))
    if declared_count == 0:
        with pytest.raises(profile.BgenProfileError, match=message):
            profile.read_header(path)
    with pytest.raises(profile.BgenProfileError, match=message):
        profile.validate_record_boundaries(path)
    with pytest.raises(profile.BgenProfileError, match=message):
        profile.profile_bgen(path, 3)
