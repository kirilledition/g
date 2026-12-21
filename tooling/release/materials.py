"""Check citation and provenance documents from the checkout through a clean wheel installation."""

from __future__ import annotations

import argparse
import email.parser
import hashlib
import importlib.metadata
import os
import tarfile
import zipfile
from pathlib import Path

import tooling.release.wheel as wheel

DESCRIPTION = "PACKAGE.md"
REPOSITORY = "https://github.com/kirilledition/g"

DOCUMENTS = {
    "CITATION.cff": "CITATION.cff",
    "vendor/openxla/LICENSE": "OpenXLA-LICENSE.txt",
    "vendor/openxla/README-provenance.md": "OpenXLA-README.md",
    "crates/compute-cuda/native/README-kernel-provenance.md": "firth-components.md",
    "crates/genotype-cuda/native/README-kernel-provenance.md": "packed8.md",
}

# Keep the files described by each notice together with the notice in the sdist.
PROVENANCE = {
    "vendor/openxla/README-provenance.md": {
        "xla/ffi/api/api.h": "xla/ffi/api/api.h` (",
        "xla/ffi/api/c_api.h": "xla/ffi/api/c_api.h` (",
        "xla/ffi/api/ffi.h": "xla/ffi/api/ffi.h` (",
        "LICENSE": "openxla/xla/blob/main/LICENSE> (",
    },
    "crates/compute-cuda/native/README-kernel-provenance.md": {
        "firth_components_kernel.cu": "source: ",
        "firth_components_kernel.compute_70.ptx": "PTX: ",
    },
    "crates/genotype-cuda/native/README-kernel-provenance.md": {
        "packed8_kernel.cu": "source: ",
        "packed8_kernel.compute_70.ptx": "PTX: ",
    },
}


def verify_document_mode(name: str, mode: int) -> None:
    """Reject execute bits on release documents while allowing different read and write masks."""
    if mode & 0o111:
        raise ValueError(f"Unexpected executable document: {name}")


def verify_description(payload: bytes, description: bytes, source: str) -> None:
    """Check the local installation guide and repository link in Python core metadata."""
    headers, separator, body = payload.replace(b"\r\n", b"\n").partition(b"\n\n")
    metadata = email.parser.BytesHeaderParser().parsebytes(headers)
    content_type = metadata.get("Description-Content-Type", "").partition(";")[0]
    if content_type != "text/markdown" or f"Repository, {REPOSITORY}" not in metadata.get_all("Project-URL", []):
        raise ValueError(f"Missing Markdown type or repository link in {source}")
    # Maturin can append a line ending to the Markdown body.
    if not separator or not description.strip() or body not in (description, description + b"\n"):
        raise ValueError(f"Package description mismatch in {source}")


def verify_source(checkout: Path, source_archive: Path) -> None:
    """Check the documented digests and compare the original files without extracting the archive."""
    sources = {*DOCUMENTS, DESCRIPTION}
    if os.name == "posix":
        for document in (*DOCUMENTS, DESCRIPTION):
            verify_document_mode(document, (checkout / document).stat().st_mode)
    for document, filenames in PROVENANCE.items():
        notice = " ".join((checkout / document).read_text(encoding="utf-8").split())
        for filename, label in filenames.items():
            source = Path(document).parent / filename
            checksum = hashlib.sha256((checkout / source).read_bytes()).hexdigest()
            if f"{label}`sha256:{checksum}`" not in notice:
                raise ValueError(f"Missing SHA-256 for {source} in {document}")
            sources.add(source.as_posix())

    prefix = source_archive.name.removesuffix(".tar.gz")
    expected = {f"{prefix}/{source}": source for source in sources}
    expected[f"{prefix}/PKG-INFO"] = "PKG-INFO"
    with tarfile.open(source_archive, "r:gz") as archive:
        seen: set[str] = set()
        for member in archive:
            if member.name not in expected:
                continue
            if not member.isfile() or member.name in seen:
                raise ValueError(f"Expected one regular source file for {member.name}")
            if expected[member.name] in (*DOCUMENTS, DESCRIPTION, "PKG-INFO"):
                verify_document_mode(member.name, member.mode)
            seen.add(member.name)
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"Unreadable source file {member.name}")
            if expected[member.name] == "PKG-INFO":
                verify_description(stream.read(), (checkout / DESCRIPTION).read_bytes(), member.name)
            elif stream.read() != (checkout / expected[member.name]).read_bytes():
                raise ValueError(f"Source archive mismatch for {member.name}")
        if missing := expected.keys() - seen:
            raise ValueError(f"Missing source files in sdist: {sorted(missing)}")


def verify_materials(
    checkout: Path, source_archive: Path, raw_wheel: Path, prepared_wheel: Path, installed_package: Path
) -> None:
    """Require the five original documents in both recorded wheels and the installed package."""
    verify_source(checkout, source_archive)
    documents = {name: (checkout / source).read_bytes() for source, name in DOCUMENTS.items()}
    for path in (raw_wheel, prepared_wheel):
        with zipfile.ZipFile(path) as archive:
            metadata = wheel.verify_wheel(archive)
            information = metadata.record.removesuffix("RECORD") + "METADATA"
            if information not in metadata.lines:
                raise ValueError(f"Missing {information} in {path}")
            verify_description(archive.read(information), (checkout / DESCRIPTION).read_bytes(), str(path))
            for name, payload in documents.items():
                member = f"g/provenance/{name}"
                if member not in metadata.lines or archive.read(member) != payload:
                    raise ValueError(f"Missing or modified {member} in {path}")
                entry = archive.getinfo(member)
                if entry.create_system == 3:  # Unix ZIP entries carry the mode in the upper 16 bits.
                    verify_document_mode(f"{path}/{member}", entry.external_attr >> 16)

    directory = installed_package / "provenance"
    if installed_package.is_symlink() or directory.is_symlink():
        raise ValueError("Expected a local provenance directory")
    for name, payload in documents.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
            raise ValueError(f"Missing or modified installed document: {name}")
        if os.name == "posix":
            verify_document_mode(str(path), path.stat().st_mode)


def main() -> int:
    """Verify a local package build and print SHA-256 values relative to site-packages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_archive", type=Path)
    parser.add_argument("raw_wheel", type=Path)
    parser.add_argument("prepared_wheel", type=Path)
    arguments = parser.parse_args()
    package = importlib.metadata.distribution("g").locate_file("g")
    if not isinstance(package, Path):
        parser.error("Expected a local installation of g")
    checkout = Path(__file__).resolve().parents[2]
    try:
        verify_materials(checkout, arguments.source_archive, arguments.raw_wheel, arguments.prepared_wheel, package)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    for name in DOCUMENTS.values():
        checksum = hashlib.sha256((package / "provenance" / name).read_bytes()).hexdigest()
        print(f"{checksum}  g/provenance/{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
