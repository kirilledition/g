"""Exercise wheel integrity and publication using only tiny synthetic archives."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import shutil
import stat
import sys
import typing
import zipfile

import pytest

import tooling.release.cyclonedx as cyclonedx
import tooling.release.prepare as prepare
import tooling.release.wheel as wheel

if typing.TYPE_CHECKING:
    from pathlib import Path

RECORD = "g-0.1.dist-info/RECORD"
BOM = "g-0.1.dist-info/sboms/g.cyclonedx.json"
MODULE = "g/module.py"
FILES = {MODULE: b"answer = 42\n", "g/data,x": b"\x00\xff", BOM: b'{"original":true}\n'}
NORMALIZED = b'{"normalized":1}\n'


def fingerprint(payload: bytes) -> str:
    encoded = base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
    return "sha256=" + encoded.rstrip(b"=").decode("ascii")


def record(files: dict[str, bytes], newline: str = "\n") -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator=newline)
    for name, payload in files.items():
        writer.writerow([name, fingerprint(payload), len(payload)])
    writer.writerow([RECORD, "", ""])
    return stream.getvalue().encode()


def archive(directory: Path, members: dict[str, bytes], module_type: int = stat.S_IFREG) -> Path:
    source = directory / "g-0.1-py3-none-any.whl"
    with zipfile.ZipFile(source, "x") as output:
        for name, data in members.items():
            entry = zipfile.ZipInfo(name, (2024, 6, 8, 10, 12, 14))
            entry.create_system = 3
            entry.external_attr = ((module_type if name == MODULE else stat.S_IFREG) | 0o644) << 16
            entry.compress_type = zipfile.ZIP_STORED if name == MODULE else zipfile.ZIP_DEFLATED
            output.writestr(entry, data)
    return source


@pytest.fixture(autouse=True)
def fake_normalizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def normalize(payload: bytes) -> bytes:
        assert payload == FILES[BOM]
        return NORMALIZED

    monkeypatch.setattr(cyclonedx, "normalize_sbom", normalize)


def rejected(source: Path) -> None:
    original = source.read_bytes()
    destination = source.parent / "output.whl"
    before = set(source.parent.iterdir())
    with pytest.raises(ValueError):
        wheel.normalize_wheel(source, destination)
    assert source.read_bytes() == original
    assert set(source.parent.iterdir()) == before


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_only_sbom_and_its_record_entry_change(tmp_path: Path, newline: str) -> None:
    source = archive(tmp_path, {**FILES, RECORD: record(FILES, newline)})
    original = source.read_bytes()
    destination = tmp_path / "output.whl"
    wheel.normalize_wheel(source, destination)
    assert source.read_bytes() == original
    expected = {**FILES, BOM: NORMALIZED}
    expected[RECORD] = record(expected, newline)
    with zipfile.ZipFile(source) as before, zipfile.ZipFile(destination) as after:
        assert before.namelist() == after.namelist() == list(expected)
        for entry in after.infolist():
            prior = before.getinfo(entry.filename)
            assert entry.date_time == prior.date_time
            assert entry.external_attr == prior.external_attr
            assert entry.compress_type == prior.compress_type
            assert after.read(entry) == expected[entry.filename]


@pytest.mark.parametrize(
    "extra",
    [
        "../escape",
        "/absolute",
        "g/../bad",
        "g//part",
        r"g\part",
        "g/",
        f"{RECORD}.jws",
        f"{RECORD}.p7s",
        "other.dist-info/RECORD",
        "g-0.1.dist-info/sboms/other.cyclonedx.json",
    ],
)
def test_unsafe_or_ambiguous_members(tmp_path: Path, extra: str) -> None:
    members = {**FILES, extra: b""}
    rejected(archive(tmp_path, {**members, RECORD: record(members)}))


@pytest.mark.parametrize("missing", [RECORD, BOM])
def test_missing_required_member(tmp_path: Path, missing: str) -> None:
    members = {name: data for name, data in FILES.items() if name != missing}
    if missing != RECORD:
        members[RECORD] = record(members)
    rejected(archive(tmp_path, members))


@pytest.mark.parametrize("member_type", [stat.S_IFLNK, stat.S_IFIFO])
def test_non_regular_member(tmp_path: Path, member_type: int) -> None:
    rejected(archive(tmp_path, {**FILES, RECORD: record(FILES)}, member_type))


def test_duplicate_zip_member(tmp_path: Path) -> None:
    source = archive(tmp_path, {**FILES, RECORD: record(FILES)})
    with pytest.warns(UserWarning, match="Duplicate name"), zipfile.ZipFile(source, "a") as output:
        output.writestr(MODULE, FILES[MODULE])
    rejected(source)


@pytest.mark.parametrize(
    "replacement",
    [
        "",
        f"{MODULE},,12\n",
        f"{MODULE},{fingerprint(FILES[MODULE])},\n",
        f"{MODULE},{fingerprint(FILES[MODULE])},13\n",
        f"{MODULE},{fingerprint(b'wrong')},12\n",
        f"{MODULE},{fingerprint(FILES[MODULE])},12\n" * 2,
        f"unknown,{fingerprint(FILES[MODULE])},12\n",
    ],
)
def test_bad_record_does_not_get_repaired(tmp_path: Path, replacement: str) -> None:
    _, remaining = record(FILES).split(b"\n", 1)
    rejected(archive(tmp_path, {**FILES, RECORD: replacement.encode() + remaining}))


def test_corrupt_member_and_invalid_zip(tmp_path: Path) -> None:
    source = archive(tmp_path, {**FILES, RECORD: record(FILES)})
    source.write_bytes(source.read_bytes().replace(FILES[MODULE], b"answer = 99\n"))
    rejected(source)
    source.write_bytes(b"not a zip")
    rejected(source)


def test_existing_destination_and_dangling_link_are_untouched(tmp_path: Path) -> None:
    source = archive(tmp_path, {**FILES, RECORD: record(FILES)})
    destination = tmp_path / "output.whl"
    destination.write_bytes(b"keep")
    dangling = tmp_path / "dangling.whl"
    dangling.symlink_to(tmp_path / "absent")
    for path in (source, destination, dangling):
        before = source.read_bytes()
        with pytest.raises(FileExistsError):
            wheel.normalize_wheel(source, path)
        assert source.read_bytes() == before and destination.read_bytes() == b"keep"
        assert dangling.is_symlink() and not dangling.exists()


def test_source_symlink_is_rejected(tmp_path: Path) -> None:
    source = archive(tmp_path, {**FILES, RECORD: record(FILES)})
    link = tmp_path / "alias.whl"
    link.symlink_to(source)
    rejected(link)
    assert link.is_symlink()


def test_change_during_normalization_is_not_published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = archive(tmp_path, {**FILES, RECORD: record(FILES)})

    def mutate(payload: bytes) -> bytes:
        assert payload == FILES[BOM]
        source.write_bytes(b"changed while open")
        return NORMALIZED

    monkeypatch.setattr(cyclonedx, "normalize_sbom", mutate)
    with pytest.raises(ValueError):
        wheel.normalize_wheel(source, tmp_path / "output.whl")
    assert source.read_bytes() == b"changed while open"
    assert list(tmp_path.iterdir()) == [source]


def test_corruption_while_copying_prevents_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = archive(tmp_path, {**FILES, RECORD: record(FILES)})
    copied: list[bytes] = []

    def corrupt(reader: typing.BinaryIO, writer: typing.BinaryIO) -> None:
        data = reader.read()
        copied.append(data)
        writer.write(bytes(len(data)))

    monkeypatch.setattr(shutil, "copyfileobj", corrupt)
    rejected(source)
    assert FILES[MODULE] in copied


def test_destination_created_during_normalization_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = archive(tmp_path, {**FILES, RECORD: record(FILES)})
    original = source.read_bytes()
    destination = tmp_path / "output.whl"

    def publish_first(payload: bytes) -> bytes:
        assert payload == FILES[BOM]
        destination.write_bytes(b"first")
        return NORMALIZED

    monkeypatch.setattr(cyclonedx, "normalize_sbom", publish_first)
    with pytest.raises(FileExistsError):
        wheel.normalize_wheel(source, destination)
    assert source.read_bytes() == original and destination.read_bytes() == b"first"
    assert set(tmp_path.iterdir()) == {source, destination}


def test_cli_keeps_wheel_filename_and_reports_final_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = archive(tmp_path, {**FILES, RECORD: record(FILES)})
    output = tmp_path / "prepared files"
    output.mkdir()
    monkeypatch.setattr(sys, "argv", ["prepare", str(source), str(output)])
    assert prepare.main() == 0
    destination = output / source.name
    checksum = hashlib.sha256(destination.read_bytes()).hexdigest()
    assert capsys.readouterr().out == f"{checksum}  {destination}\n"
    with pytest.raises(SystemExit) as error:
        prepare.main()
    assert error.value.code == 2
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == checksum
