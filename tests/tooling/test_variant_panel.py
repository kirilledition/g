"""Byte-level checks of local Layout 2 filtering by ordered, REF-first variant keys."""

from __future__ import annotations

import hashlib
import json
import stat
import struct
import typing
import zlib

import pytest

from tooling.benchmark import variant_panel
from tooling.workbench import profile

if typing.TYPE_CHECKING:
    from pathlib import Path

HEADER = b"CHROM\tGENPOS\tID\tALLELE0\tALLELE1\n"
FIRST = b"22\t0\tprivate_shared\tA\tC\n"
SECOND = b"22\t0\tprivate_shared\tA\tT\n"
LAST = b"5\t4294967295\tprivate_other\tG\tAA\n"
PADDED_LAST = b"0" + LAST
SAMPLE = b"ID_1 ID_2 missing\r\n0 0 0\r\nfamily private_001 0\r\nfamily private_002 0\r\n"
SHARED_INDIVIDUAL = SAMPLE.replace(b"family private_002", b"other private_001")
PAIRS = (b"family_private_001", b"family_private_002")
INDIVIDUALS = (b"private_001", b"private_002")


def sized(value: bytes, width: int) -> bytes:
    return len(value).to_bytes(width, "little") + value


def record(key: bytes, *, compressed: bool) -> bytes:
    """Write a distinct SNPID and RSID, a called sample and a preserved missing call."""
    chromosome, position, identifier, reference, alternate = key.rstrip(b"\n").split(b"\t")
    metadata = b"".join(sized(value, 2) for value in (b"private_snp", identifier, chromosome))
    metadata += struct.pack("<IH", int(position), 2) + sized(reference, 4) + sized(alternate, 4)
    payload = struct.pack("<IHBB", 2, 2, 2, 2) + bytes([2, 130, 0, 8, 255, 0, 0, 0])
    if compressed:
        payload = struct.pack("<I", len(payload)) + zlib.compress(payload, level=0)
    return metadata + sized(payload, 4)


def bgen(*keys: bytes, compressed: bool = True, embedded: tuple[bytes, bytes] | None = None) -> bytes:
    """Include optional header data, an embedded sample block and offset padding."""
    extension = b"custom"
    padding = b"\0padding\xff"
    flags = 8 | int(compressed)
    identifiers = b""
    if embedded is not None:
        flags |= 1 << 31
        names = b"".join(sized(identifier, 2) for identifier in embedded)
        identifiers = struct.pack("<II", len(names) + 8, 2) + names
    length = 20 + len(extension)
    header = struct.pack("<IIII4s", length + len(identifiers + padding), length, len(keys), 2, b"bgen")
    prefix = header + extension + struct.pack("<I", flags) + identifiers + padding
    return prefix + b"".join(record(key, compressed=compressed) for key in keys)


def arguments(directory: Path, source: bytes, keys: bytes, sample: bytes = SAMPLE) -> list[str]:
    command: list[str] = []
    for name, content in (("bgen", source), ("sample", sample), ("keys", keys)):
        path = directory / f"source.{name}"
        path.write_bytes(content)
        command.extend([f"--{name}", str(path)])
    return [*command, "--out", str(directory / "panel")]


@pytest.mark.parametrize(("compressed", "embedded"), [(True, PAIRS), (False, None)])
@pytest.mark.parametrize("selected", [(SECOND,), (FIRST, LAST), (FIRST, SECOND, LAST)], ids=["one", "subset", "all"])
def test_selection_preserves_record_bytes_and_physical_order(
    tmp_path: Path, selected: tuple[bytes, ...], *, compressed: bool, embedded: tuple[bytes, bytes] | None
) -> None:
    source = bgen(FIRST, SECOND, LAST, compressed=compressed, embedded=embedded)
    requested = HEADER + b"".join(reversed(selected))
    ordered = HEADER + b"".join(selected)
    expected = bgen(*selected, compressed=compressed, embedded=embedded)
    command = arguments(tmp_path, source, requested)
    variant_panel.main(command)
    output = tmp_path / "panel"
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert (output / "panel.bgen").read_bytes() == expected
    assert (output / "panel.sample").read_bytes() == SAMPLE
    assert (output / "panel.keys.tsv").read_bytes() == ordered
    receipt = json.loads((output / "panel.json").read_bytes())
    assert receipt["schema_version"] == 1
    assert receipt["chromosomes"] == (["22", "5"] if LAST in selected else ["22"])
    assert variant_panel.read_receipt(output / "panel.json").chromosomes == tuple(receipt["chromosomes"])
    assert receipt["sample_count"] == 2
    assert receipt["source_variant_count"] == 3
    assert receipt["expected_variant_count"] == len(selected)
    for field, content in (
        ("source_bgen_sha256", source),
        ("sample_sha256", SAMPLE),
        ("keys_sha256", requested),
        ("bgen_sha256", expected),
        ("ordered_keys_sha256", ordered),
    ):
        assert receipt[field] == hashlib.sha256(content).hexdigest()
    assert (tmp_path / "source.bgen").read_bytes() == source


def test_padded_bgen_chromosome_retains_record_bytes_and_outputs_canonical_key(tmp_path: Path) -> None:
    variant_panel.main(arguments(tmp_path, bgen(FIRST, PADDED_LAST), HEADER + LAST))
    output = tmp_path / "panel"
    assert (output / "panel.bgen").read_bytes() == bgen(PADDED_LAST)
    assert (output / "panel.keys.tsv").read_bytes() == HEADER + LAST
    assert variant_panel.read_receipt(output / "panel.json").chromosomes == ("5",)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 2),
        ("schema_version", True),
        ("source_bgen_sha256", "z" * 64),
        ("ordered_keys_sha256", "1" * 63),
        ("sample_count", 0),
        ("source_variant_count", 2**32),
        ("expected_variant_count", 4),
        ("expected_variant_count", 1),
        ("chromosomes", ["05"]),
        ("chromosomes", ["5", "5"]),
        ("chromosomes", []),
        ("extra", "unknown"),
    ],
)
def test_reject_malformed_receipt(tmp_path: Path, field: str, value: object) -> None:
    document: dict[str, object] = {
        "schema_version": 1,
        "source_bgen_sha256": "a" * 64,
        "sample_sha256": "b" * 64,
        "keys_sha256": "c" * 64,
        "bgen_sha256": "d" * 64,
        "ordered_keys_sha256": "e" * 64,
        "sample_count": 2,
        "source_variant_count": 3,
        "expected_variant_count": 2,
        "chromosomes": ["22", "5"],
    }
    document[field] = value
    path = tmp_path / "panel.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        variant_panel.read_receipt(path)


@pytest.mark.parametrize(
    "keys",
    [
        HEADER,
        HEADER + PADDED_LAST,
        HEADER + FIRST + FIRST,
        HEADER + FIRST + LAST.replace(b"private_other", b"private_absent"),
        HEADER + FIRST.replace(b"private_shared", b"private_snp"),
        HEADER + FIRST.replace(b"A\tC", b"C\tA"),
        HEADER + FIRST.replace(b"A\tC", b"G\tC"),
        HEADER + FIRST.replace(b"22\t", b"022\t"),
        HEADER + FIRST.replace(b"\t0\t", b"\t4294967296\t"),
        HEADER + FIRST.replace(b"\t0\t", b"\tprivate_position\t"),
        HEADER + FIRST.replace(b"\t", b" "),
        HEADER + FIRST.rstrip() + b"\tprivate_extra\n",
        HEADER + FIRST.replace(b"shared", b"\xff"),
        HEADER.replace(b"ALLELE1", b"ALLELE0") + FIRST,
    ],
)
def test_reject_invalid_or_unmatched_keys(tmp_path: Path, keys: bytes, capsys: pytest.CaptureFixture[str]) -> None:
    assert_rejected(tmp_path, arguments(tmp_path, bgen(FIRST, SECOND, LAST), keys), capsys)


@pytest.mark.parametrize(
    "source",
    [
        bgen(FIRST, FIRST, LAST),
        bgen(FIRST, LAST, LAST),
        bgen(FIRST, LAST, PADDED_LAST),
        bgen(FIRST, LAST)[:-1],
        bgen(FIRST, LAST) + b"trailing",
        bgen(FIRST, LAST.replace(b"private_other", b"")),
        bgen(FIRST, LAST.replace(b"private_other", b".")),
        bgen(FIRST, LAST.replace(b"private_other", b"NA")),
        bgen(FIRST, LAST.replace(b"5\t", b"X\t", 1)),
    ],
    ids=["duplicate", "unselected-duplicate", "alias", "truncated", "trailing", "empty", "dot", "NA", "non-autosomal"],
)
def test_scan_rejects_bad_source_even_after_last_match(
    tmp_path: Path, source: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    assert_rejected(tmp_path, arguments(tmp_path, source, HEADER + FIRST), capsys)


def test_selected_chromosome_cannot_span_disjoint_blocks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = bgen(FIRST, LAST, SECOND)
    assert_rejected(tmp_path, arguments(tmp_path, source, HEADER + FIRST + SECOND + LAST), capsys)
    variant_panel.main(arguments(tmp_path, source, HEADER + SECOND + FIRST))
    assert (tmp_path / "panel/panel.bgen").read_bytes() == bgen(FIRST, SECOND)


def test_identical_alleles_are_invalid_even_when_requested(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    invalid = FIRST.replace(b"A\tC", b"A\tA")
    assert_rejected(tmp_path, arguments(tmp_path, bgen(invalid), HEADER + invalid), capsys)


def test_matrix_requires_literal_chromosome_keys(tmp_path: Path) -> None:
    variant_panel.main(arguments(tmp_path, bgen(PADDED_LAST), HEADER + LAST))
    panel = tmp_path / "panel/panel.bgen"
    receipt = variant_panel.read_receipt(panel.with_suffix(".json"))
    with pytest.raises(ValueError, match="unpadded"):
        variant_panel.verify_matrix_layout(panel, profile.read_header(panel), receipt)


def test_mismatched_sample_count(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sample = SAMPLE + b"family private_extra 0\n"
    assert_rejected(tmp_path, arguments(tmp_path, bgen(FIRST), HEADER + FIRST, sample), capsys)


@pytest.mark.parametrize(
    ("sample", "embedded"),
    [(SAMPLE, INDIVIDUALS), (SHARED_INDIVIDUAL, (PAIRS[0], b"other_private_001"))],
    ids=["unique-iid", "distinct-families"],
)
def test_embedded_samples_preserve_unambiguous_identity_order(
    tmp_path: Path, sample: bytes, embedded: tuple[bytes, bytes]
) -> None:
    source = bgen(FIRST, embedded=embedded)
    variant_panel.main(arguments(tmp_path, source, HEADER + FIRST, sample))
    assert (tmp_path / "panel/panel.bgen").read_bytes() == source
    assert (tmp_path / "panel/panel.sample").read_bytes() == sample


@pytest.mark.parametrize(
    ("sample", "embedded"),
    [
        (SAMPLE, PAIRS[::-1]),
        (SAMPLE, INDIVIDUALS[::-1]),
        (SAMPLE, (PAIRS[0], INDIVIDUALS[1])),
        (SAMPLE, (INDIVIDUALS[0], PAIRS[1])),
        (SAMPLE, (PAIRS[0], b"other_private_002")),
        (SHARED_INDIVIDUAL, (b"private_001", b"private_001")),
        (SHARED_INDIVIDUAL, (b"other_private_001", PAIRS[0])),
    ],
    ids=["reverse-pairs", "reverse-iid", "mixed", "mixed-other", "changed-family", "ambiguous", "reverse-families"],
)
def test_embedded_samples_reject_ambiguous_or_inconsistent_order(
    tmp_path: Path, sample: bytes, embedded: tuple[bytes, bytes], capsys: pytest.CaptureFixture[str]
) -> None:
    command = arguments(tmp_path, bgen(FIRST, embedded=embedded), HEADER + FIRST, sample)
    assert_rejected(tmp_path, command, capsys)


@pytest.mark.parametrize("rows", [FIRST, FIRST + FIRST, LAST + PADDED_LAST], ids=["missing", "duplicate", "alias"])
def test_reference_requires_each_site_once_in_any_order(tmp_path: Path, rows: bytes) -> None:
    keys = tmp_path / "panel.keys.tsv"
    reference = tmp_path / "results.regenie"
    keys.write_bytes(HEADER + FIRST + LAST)
    reference.write_bytes(HEADER + PADDED_LAST + FIRST)
    variant_panel.verify_reference_keys(reference, keys)
    reference.write_bytes(HEADER + rows)
    with pytest.raises(ValueError):
        variant_panel.verify_reference_keys(reference, keys)


def test_existing_directory_is_never_reused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = tmp_path / "panel"
    directory.mkdir()
    marker = directory / "panel.bgen"
    marker.write_bytes(b"preserved")
    assert_rejected(tmp_path, arguments(tmp_path, bgen(FIRST), HEADER + FIRST), capsys)
    assert marker.read_bytes() == b"preserved"


def assert_rejected(directory: Path, command: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        variant_panel.main(command)
    assert error.value.code == 2
    assert "private_" not in capsys.readouterr().err
    assert not (directory / "panel/panel.json").exists()
