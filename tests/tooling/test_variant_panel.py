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
    assert "selection_sha256" not in receipt
    assert "source_ordered_keys_sha256" not in receipt and "chromosome_rewrites" not in receipt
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


@pytest.mark.parametrize(("compressed", "embedded"), [(True, PAIRS), (False, None)])
def test_canonicalize_selected_records_and_prove_the_source(
    tmp_path: Path, *, compressed: bool, embedded: tuple[bytes, bytes] | None
) -> None:
    """Exercise all aliases in reverse block order, with two distinct keys at one position."""
    labels = [str(number) for number in range(9, 0, -1)]
    selected = [FIRST.replace(b"22", label.encode(), 1) for label in labels]
    selected.append(SECOND.replace(b"22", b"1", 1))
    padded = [b"0" + key for key in selected]
    source = bgen(PADDED_LAST.replace(b"05", b"09", 1), *padded, SECOND, compressed=compressed, embedded=embedded)
    requested = HEADER + SECOND + b"".join(reversed(selected))
    command = arguments(tmp_path, source, requested)
    index = tmp_path / "source.bgen.bgi"
    index.write_bytes(b"unrelated")
    variant_panel.main([*command, "--canonicalize-chromosomes"])
    output = tmp_path / "panel"
    panel = output / "panel.bgen"
    expected = bgen(*selected, SECOND, compressed=compressed, embedded=embedded)
    ordered = HEADER + b"".join(selected) + SECOND
    original = HEADER + b"".join(padded) + SECOND
    assert panel.read_bytes() == expected
    assert (output / "panel.sample").read_bytes() == SAMPLE
    assert (output / "panel.keys.tsv").read_bytes() == ordered
    assert (tmp_path / "source.bgen").read_bytes() == source
    assert index.read_bytes() == b"unrelated" and not list(output.glob("*.bgi"))
    receipt = json.loads((output / "panel.json").read_bytes())
    assert receipt["schema_version"] == 2
    assert "selection_sha256" not in receipt
    assert receipt["chromosome_rewrites"] == [
        {"source": "0" + name, "target": name, "variant_count": 2 if name == "1" else 1} for name in labels
    ]
    for field, content in (
        ("source_bgen_sha256", source),
        ("sample_sha256", SAMPLE),
        ("keys_sha256", requested),
        ("source_ordered_keys_sha256", original),
        ("bgen_sha256", expected),
        ("ordered_keys_sha256", ordered),
    ):
        assert receipt[field] == hashlib.sha256(content).hexdigest()
    validated = variant_panel.read_receipt(output / "panel.json")
    assert variant_panel.verify_matrix_layout(panel, profile.read_header(panel), validated) == (*labels, "22")


def test_unselected_alias_does_not_generate_a_rewrite(tmp_path: Path) -> None:
    command = arguments(tmp_path, bgen(PADDED_LAST, FIRST), HEADER + FIRST)
    variant_panel.main([*command, "--canonicalize-chromosomes"])
    output = tmp_path / "panel"
    assert (output / "panel.bgen").read_bytes() == bgen(FIRST)
    receipt = variant_panel.read_receipt(output / "panel.json")
    assert isinstance(receipt, variant_panel.CanonicalPanelReceipt)
    assert receipt.chromosome_rewrites == ()
    assert receipt.source_ordered_keys_sha256 == receipt.ordered_keys_sha256


@pytest.mark.parametrize(
    "rows",
    [
        (PADDED_LAST, LAST),
        (PADDED_LAST, PADDED_LAST),
        (PADDED_LAST, LAST.replace(b"private_other", b"private_new")),
        (b"0" + PADDED_LAST,),
        (b"chr" + PADDED_LAST,),
    ],
    ids=["collision", "duplicate", "mixed-labels", "extra-zero", "prefix"],
)
def test_canonicalization_rejects_ambiguity_even_outside_selection(
    tmp_path: Path, rows: tuple[bytes, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    command = arguments(tmp_path, bgen(FIRST, *rows), HEADER + FIRST)
    assert_rejected(tmp_path, [*command, "--canonicalize-chromosomes"], capsys)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 1),
        ("schema_version", 3),
        ("source_ordered_keys_sha256", "z" * 64),
        ("chromosome_rewrites", None),
        ("chromosome_rewrites", [{"source": "05", "target": "5", "variant_count": 1}] * 2),
        ("source", "005"),
        ("target", "6"),
        ("variant_count", 0),
        ("variant_count", True),
        ("variant_count", 2),
        ("extra", "unknown"),
    ],
)
def test_canonicalization_rejects_invalid_receipts(tmp_path: Path, field: str, value: object) -> None:
    command = arguments(tmp_path, bgen(PADDED_LAST), HEADER + LAST)
    variant_panel.main([*command, "--canonicalize-chromosomes"])
    path = tmp_path / "panel/panel.json"
    document = json.loads(path.read_bytes())
    if field in document:
        document[field] = value
    else:
        document["chromosome_rewrites"][0][field] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        variant_panel.read_receipt(path)


@pytest.mark.parametrize("change", ["source", "count", "omit", "physical"])
def test_recheck_source_evidence_and_literal_keys(tmp_path: Path, change: str) -> None:
    other = LAST.replace(b"private_other", b"private_new")
    source = bgen(PADDED_LAST, b"0" + other, FIRST)
    command = arguments(tmp_path, source, HEADER + LAST + other + FIRST)
    variant_panel.main([*command, "--canonicalize-chromosomes"])
    path = tmp_path / "panel/panel.json"
    panel = path.with_suffix(".bgen")
    document = json.loads(path.read_bytes())
    if change == "source":
        document["source_ordered_keys_sha256"] = "0" * 64
    elif change == "count":
        document["chromosome_rewrites"][0]["variant_count"] = 1
    elif change == "omit":
        document["chromosome_rewrites"] = []
    else:
        panel.write_bytes(source)
    path.write_text(json.dumps(document))
    receipt = variant_panel.read_receipt(path)
    with pytest.raises(ValueError, match="unpadded" if change == "physical" else "source chromosome"):
        variant_panel.verify_matrix_layout(panel, profile.read_header(panel), receipt)


def pin_selection(directory: Path, *, total: int = 3, selected: int = 2) -> str:
    """Freeze one internally consistent INFO summary for a synthetic key subset."""
    selection = {
        "schema_version": 1,
        "source_bgen_sha256": hashlib.sha256((directory / "source.bgen").read_bytes()).hexdigest(),
        "source_variant_count": total,
        "selected_keys_sha256": hashlib.sha256((directory / "source.keys").read_bytes()).hexdigest(),
        "selected_variant_count": selected,
        "min_info": 0.9,
        "eligible_histogram": [total - selected, selected],
        "quality": [
            {"label": "Y1", "sample_list_sha256": "a" * 64, "table_sha256": "b" * 64, "eligible_count": selected}
        ],
    }
    contents = (json.dumps(selection, indent=2, sort_keys=True) + "\n").encode()
    (directory / "selection.json").write_bytes(contents)
    return hashlib.sha256(contents).hexdigest()


@pytest.mark.parametrize("canonicalize", [False, True])
def test_pin_selection_and_recheck_independent_copy(tmp_path: Path, *, canonicalize: bool) -> None:
    source = bgen(FIRST, SECOND, PADDED_LAST if canonicalize else LAST)
    command = arguments(tmp_path, source, HEADER + FIRST + LAST)
    if canonicalize:
        command.append("--canonicalize-chromosomes")
    digest = pin_selection(tmp_path)
    variant_panel.main([*command, "--selection-sha256", digest])
    output = tmp_path / "panel"
    selection = output / "selection.json"
    assert stat.S_IMODE(selection.stat().st_mode) == 0o600
    assert selection.read_bytes() == (tmp_path / "selection.json").read_bytes()
    (tmp_path / "selection.json").write_bytes(b"changed")
    panel = output / "panel.bgen"
    assert panel.read_bytes() == bgen(FIRST, LAST)
    receipt = variant_panel.read_receipt(output / "panel.json")
    assert receipt.schema_version == 3 and receipt.selection_sha256 == digest
    assert isinstance(receipt, variant_panel.CanonicalPanelReceipt) == canonicalize
    assert variant_panel.verify_matrix_layout(panel, profile.read_header(panel), receipt) == ("22", "5")
    selection.write_bytes(selection.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        variant_panel.read_receipt(output / "panel.json")
    selection.unlink()
    with pytest.raises(ValueError, match="regular file"):
        variant_panel.read_receipt(output / "panel.json")


@pytest.mark.parametrize(
    "change", ["source", "keys", "reordered", "total", "selected", "missing", "digest", "invalid", "repeated"]
)
def test_reject_unbound_selection_before_publishing(
    tmp_path: Path, change: str, capsys: pytest.CaptureFixture[str]
) -> None:
    command = arguments(tmp_path, bgen(FIRST, SECOND, LAST), HEADER + FIRST + LAST)
    digest = pin_selection(tmp_path, total=4 if change == "total" else 3, selected=1 if change == "selected" else 2)
    if change == "source":
        (tmp_path / "source.bgen").write_bytes(bgen(FIRST, SECOND, LAST, compressed=False))
    elif change == "keys":
        (tmp_path / "source.keys").write_bytes(HEADER + SECOND + LAST)
    elif change == "reordered":
        (tmp_path / "source.keys").write_bytes(HEADER + LAST + FIRST)
    elif change == "missing":
        (tmp_path / "selection.json").unlink()
    elif change == "digest":
        digest = "0" * 64
    elif change == "invalid":
        digest = "x" * 64
    elif change == "repeated":
        command.extend(["--selection-sha256", digest])
    assert_rejected(tmp_path, [*command, "--selection-sha256", digest], capsys)
    assert not (tmp_path / "panel").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 2),
        ("selection_sha256", "0" * 64),
        ("source_bgen_sha256", "0" * 64),
        ("source_variant_count", 4),
        ("expected_variant_count", 3),
        ("keys_sha256", "0" * 64),
        ("ordered_keys_sha256", "0" * 64),
        ("chromosome_rewrites", None),
        ("source_ordered_keys_sha256", None),
    ],
)
def test_reject_rebinding_after_publication(tmp_path: Path, field: str, value: object) -> None:
    command = arguments(tmp_path, bgen(FIRST, SECOND, PADDED_LAST), HEADER + FIRST + LAST)
    variant_panel.main([*command, "--canonicalize-chromosomes", "--selection-sha256", pin_selection(tmp_path)])
    path = tmp_path / "panel/panel.json"
    document = json.loads(path.read_bytes())
    if value is None:
        del document[field]
    else:
        document[field] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        variant_panel.read_receipt(path)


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


@pytest.mark.parametrize("option", ["--sample", "--bgen", "--keys", "--out"])
def test_ambiguous_panel_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str], option: str) -> None:
    command = arguments(tmp_path, bgen(FIRST, LAST), HEADER + FIRST)
    assert_rejected(tmp_path, [*command, option, command[command.index(option) + 1]], capsys)
