"""Normalize the CycloneDX document in a locally built, unsigned Maturin wheel."""

from __future__ import annotations

import base64
import copy
import csv
import hashlib
import io
import os
import shutil
import stat
import tempfile
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

from tooling.release import cyclonedx


@dataclass(frozen=True)
class WheelMetadata:
    """Metadata paths and verified lines in their original RECORD order."""

    record: str
    sbom: str
    lines: dict[str, str]


def validate_member(member: zipfile.ZipInfo) -> None:
    """Reject ambiguous paths, signatures and non-regular members before reading any payload."""
    name = member.filename
    parts = name.split("/")
    if (
        name != member.orig_filename
        or "\\" in name
        or ":" in name
        or any(part in ("", ".", "..") for part in parts)
        or any(ord(character) < 32 for character in name)
    ):
        raise ValueError(f"Unsafe wheel member name: {name!r}")
    if parts[-1].casefold() in ("record.jws", "record.p7s", "record.sig"):
        raise ValueError("Refusing to modify a signed wheel")
    if stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFREG) or member.external_attr & 0x10:
        raise ValueError(f"Expected a regular wheel member: {name}")
    if member.extra or member.flag_bits & 1 or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"Unsupported ZIP fields, encryption or compression: {name}")


def record_digest(digest: bytes) -> str:
    """Encode a SHA-256 digest as an unpadded wheel RECORD field."""
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def verify_wheel(archive: zipfile.ZipFile) -> WheelMetadata:
    """Verify complete, unique RECORD coverage and check each payload's SHA-256 and size."""
    names = set(archive.namelist())
    if len(names) != len(archive.infolist()):
        raise ValueError("Duplicate wheel member")
    for member in archive.infolist():
        validate_member(member)
    roots = {name.partition("/")[0] for name in names}
    directories = {root for root in roots if root.endswith(".dist-info")}
    documents = [name for name in names if name.endswith(".cyclonedx.json")]
    if len(directories) != 1 or len(documents) != 1:
        raise ValueError("Expected one .dist-info directory and one CycloneDX SBOM")
    directory = directories.pop()
    record = f"{directory}/RECORD"
    sbom = documents[0]
    if record not in names or sbom.rpartition("/")[0] != f"{directory}/sboms":
        raise ValueError("Missing RECORD or misplaced CycloneDX SBOM")

    lines: dict[str, str] = {}
    for line in io.StringIO(archive.read(record).decode("utf-8"), newline=""):
        row = next(csv.reader([line], strict=True))
        if len(row) != 3:
            raise ValueError("Malformed RECORD row")
        name, expected, size = row
        if name in lines or name not in names:
            raise ValueError(f"Duplicate or unknown RECORD entry: {name}")
        lines[name] = line
        if name == record:
            if expected or size:
                raise ValueError("RECORD must omit its own hash and size")
            continue
        checksum = hashlib.sha256()
        length = 0
        with archive.open(name) as stream:
            while block := stream.read(1024 * 1024):
                checksum.update(block)
                length += len(block)
        if (
            length != archive.getinfo(name).file_size
            or size != str(length)
            or expected != record_digest(checksum.digest())
        ):
            raise ValueError(f"Invalid RECORD hash or size: {name}")
    if lines.keys() != names:
        raise ValueError("Incomplete wheel RECORD")
    return WheelMetadata(record, sbom, lines)


def normalized_metadata(archive: zipfile.ZipFile, metadata: WheelMetadata) -> dict[str, bytes]:
    """Prepare only the normalized SBOM and its one updated RECORD line."""
    original = archive.read(metadata.sbom)
    normalized = cyclonedx.normalize_sbom(original)
    lines = metadata.lines.copy()
    if normalized != original:
        line = lines[metadata.sbom]
        ending = line[len(line.rstrip("\r\n")) :]
        output = io.StringIO(newline="")
        checksum = record_digest(hashlib.sha256(normalized).digest())
        csv.writer(output, lineterminator=ending).writerow([metadata.sbom, checksum, len(normalized)])
        lines[metadata.sbom] = output.getvalue()
    return {metadata.sbom: normalized, metadata.record: "".join(lines.values()).encode("utf-8")}


def stage_wheel(source: zipfile.ZipFile, staged: Path) -> None:
    """Stream unchanged members and verify the newly closed archive against the expected RECORD."""
    replacements = normalized_metadata(source, verify_wheel(source))
    with zipfile.ZipFile(staged, "x") as target:
        target.comment = source.comment
        for member in source.infolist():
            with target.open(copy.copy(member), "w") as output:
                if member.filename in replacements:
                    output.write(replacements[member.filename])
                else:
                    with source.open(member) as stream:
                        shutil.copyfileobj(stream, output)
    with zipfile.ZipFile(staged) as checked:
        verify_wheel(checked)
        if checked.namelist() != source.namelist() or any(
            checked.read(name) != contents for name, contents in replacements.items()
        ):
            raise ValueError("Staged wheel differs from the expected contents")


def normalize_wheel(source: Path, destination: Path) -> None:
    """Write a checked copy while keeping the source and existing destinations intact.

    Requires os.link on the host platform and hard links on the destination filesystem.
    There is no overwrite-capable fallback on unsupported platforms.

    Args:
        source: Regular unsigned wheel with SHA-256 RECORD entries.
        destination: New wheel path in an existing directory supporting hard links.

    Raises:
        ValueError: The input is invalid or changed, or the new wheel fails validation.
        FileExistsError: The destination already exists.
        OSError: An I/O operation fails, including when the filesystem lacks hard-link support.

    """
    if destination.exists(follow_symlinks=False):
        raise FileExistsError(destination)
    before = source.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("Expected a regular wheel file")
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "candidate.whl"
        try:
            with zipfile.ZipFile(source) as archive:
                stage_wheel(archive, staged)
        except (zipfile.BadZipFile, csv.Error, EOFError, zlib.error) as error:
            raise ValueError("Invalid wheel archive or RECORD") from error
        try:
            after = source.lstat()
        except FileNotFoundError as error:
            raise ValueError("Source wheel disappeared during normalization") from error
        if (
            not os.path.samestat(before, after)
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns
        ):
            raise ValueError("Source wheel changed during normalization")
        # An exclusive hard link also handles a destination created while we were validating.
        os.link(staged, destination)
