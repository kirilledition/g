"""Compare the release documents with their original sources across all packaging steps."""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import stat
import tarfile
import zipfile
from pathlib import Path

import pytest

import tooling.release.materials as materials
import tooling.release.wheel as wheel

CHECKOUT = Path(__file__).resolve().parents[2]
OPENXLA = "vendor/openxla"
FIRTH = "crates/compute-cuda/native"
PACKED = "crates/genotype-cuda/native"
ARTIFACTS = [
    *(f"{OPENXLA}/xla/ffi/api/{name}.h" for name in ("api", "c_api", "ffi")),
    f"{FIRTH}/firth_components_kernel.cu",
    f"{FIRTH}/firth_components_kernel.compute_70.ptx",
    f"{PACKED}/packed8_kernel.cu",
    f"{PACKED}/packed8_kernel.compute_70.ptx",
]
SOURCES = [*materials.DOCUMENTS, *ARTIFACTS, "PACKAGE.md"]
DESCRIPTION = (CHECKOUT / "PACKAGE.md").read_bytes()
METADATA = (
    b"Metadata-Version: 2.4\n"
    b"Project-URL: Repository, https://github.com/kirilledition/g\n"
    b"Description-Content-Type: text/markdown; charset=UTF-8; variant=GFM\n\n" + DESCRIPTION + b"\n"
)
EXECUTABLE_MODES = (0o744, 0o654, 0o645)


def copy_checkout(root: Path) -> Path:
    checkout = root / "checkout"
    for name in SOURCES:
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CHECKOUT / name, target)
    return checkout


def write_source(
    root: Path, checkout: Path, members: list[str], *, modes: dict[str, int] | None = None, metadata: bytes = METADATA
) -> None:
    def set_mode(member: tarfile.TarInfo) -> tarfile.TarInfo:
        source = member.name.partition("/")[2]
        if modes is not None and source in modes:
            member.mode = modes[source]
        return member

    with tarfile.open(root / "g-0.1.0.tar.gz", "w:gz") as archive:
        information = tarfile.TarInfo("g-0.1.0/PKG-INFO")
        information.size = len(metadata)
        archive.addfile(information, io.BytesIO(metadata))
        for name in members:
            archive.add(checkout / name, arcname=f"g-0.1.0/{name}", filter=set_mode)


def write_wheel(
    path: Path, documents: dict[str, bytes], *, modes: dict[str, int] | None = None, description: bytes = METADATA
) -> None:
    metadata = "g-0.1.0.dist-info"
    members = {f"g/provenance/{name}": content for name, content in documents.items()}
    members[f"{metadata}/METADATA"] = description
    members[f"{metadata}/sboms/g.cyclonedx.json"] = b"{}"
    with zipfile.ZipFile(path, "w") as archive:
        lines: list[str] = []
        for name, content in members.items():
            member = zipfile.ZipInfo(name)
            member.create_system = 3
            member.external_attr = (stat.S_IFREG | (modes or {}).get(name, 0o600)) << 16
            archive.writestr(member, content)
            digest = wheel.record_digest(hashlib.sha256(content).digest())
            lines.append(f"{name},{digest},{len(content)}\n")
        archive.writestr(f"{metadata}/RECORD", "".join(lines) + f"{metadata}/RECORD,,\n")
    with zipfile.ZipFile(path) as archive:
        wheel.verify_wheel(archive)


def assemble(root: Path, checkout: Path = CHECKOUT) -> dict[str, bytes]:
    write_source(root, checkout, SOURCES)
    documents = {name: (checkout / source).read_bytes() for source, name in materials.DOCUMENTS.items()}
    write_wheel(root / "raw.whl", documents)
    write_wheel(root / "prepared.whl", documents)
    directory = root / "g/provenance"
    directory.mkdir(parents=True)
    for name, content in documents.items():
        (directory / name).write_bytes(content)
    return documents


def verify(root: Path, checkout: Path = CHECKOUT) -> None:
    materials.verify_materials(checkout, root / "g-0.1.0.tar.gz", root / "raw.whl", root / "prepared.whl", root / "g")


def test_release_matches_checkout(tmp_path: Path) -> None:
    assert len(materials.DOCUMENTS) == len(set(materials.DOCUMENTS.values())) == 5
    assemble(tmp_path)
    verify(tmp_path)


@pytest.mark.parametrize("mode", [0o600, 0o644])
def test_non_executable_document_modes_are_allowed(tmp_path: Path, mode: int) -> None:
    checkout = copy_checkout(tmp_path)
    documents = assemble(tmp_path, checkout)
    if os.name == "posix":
        for source, name in materials.DOCUMENTS.items():
            (checkout / source).chmod(mode)
            (tmp_path / "g/provenance" / name).chmod(mode)
    write_source(tmp_path, checkout, SOURCES, modes=dict.fromkeys(materials.DOCUMENTS, mode))
    for path in ("raw.whl", "prepared.whl"):
        write_wheel(tmp_path / path, documents, modes={f"g/provenance/{name}": mode for name in documents})
    verify(tmp_path, checkout)


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX execute permissions.")
@pytest.mark.parametrize("installed", [False, True], ids=["checkout", "installed"])
@pytest.mark.parametrize("source", materials.DOCUMENTS)
@pytest.mark.parametrize("mode", EXECUTABLE_MODES)
def test_executable_local_document(tmp_path: Path, source: str, mode: int, *, installed: bool) -> None:
    checkout = copy_checkout(tmp_path)
    assemble(tmp_path, checkout)
    target = tmp_path / "g/provenance" / materials.DOCUMENTS[source] if installed else checkout / source
    target.chmod(mode)
    with pytest.raises(ValueError, match=r"(?i)executable"):
        verify(tmp_path, checkout)


@pytest.mark.parametrize("source", materials.DOCUMENTS)
@pytest.mark.parametrize("mode", EXECUTABLE_MODES)
def test_executable_sdist_document(tmp_path: Path, source: str, mode: int) -> None:
    assemble(tmp_path)
    write_source(tmp_path, CHECKOUT, SOURCES, modes={source: mode})
    with pytest.raises(ValueError, match=r"(?i)executable"):
        verify(tmp_path)


@pytest.mark.parametrize("filename", ["raw.whl", "prepared.whl"])
@pytest.mark.parametrize("document", materials.DOCUMENTS.values())
@pytest.mark.parametrize("mode", EXECUTABLE_MODES)
def test_executable_wheel_document_with_unchanged_record(
    tmp_path: Path, filename: str, document: str, mode: int
) -> None:
    documents = assemble(tmp_path)
    path = tmp_path / filename
    with zipfile.ZipFile(path) as archive:
        record = archive.read("g-0.1.0.dist-info/RECORD")
    write_wheel(path, documents, modes={f"g/provenance/{document}": mode})
    with zipfile.ZipFile(path) as archive:
        assert archive.read("g-0.1.0.dist-info/RECORD") == record
    with pytest.raises(ValueError, match=r"(?i)executable"):
        verify(tmp_path)


@pytest.mark.parametrize("missing", ["CITATION.cff", "PACKAGE.md", f"{FIRTH}/firth_components_kernel.cu"])
def test_missing_source_from_distribution(tmp_path: Path, missing: str) -> None:
    assemble(tmp_path)
    write_source(tmp_path, CHECKOUT, [name for name in SOURCES if name != missing])
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_duplicate_source_even_when_bytes_match(tmp_path: Path) -> None:
    assemble(tmp_path)
    write_source(tmp_path, CHECKOUT, [*SOURCES, "CITATION.cff"])
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_raw_wheel_missing_citation_with_valid_record(tmp_path: Path) -> None:
    documents = assemble(tmp_path)
    del documents["CITATION.cff"]
    write_wheel(tmp_path / "raw.whl", documents)
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_prepared_wheel_swapped_documents_with_valid_record(tmp_path: Path) -> None:
    documents = assemble(tmp_path)
    first, second = "firth-components.md", "packed8.md"
    documents[first], documents[second] = documents[second], documents[first]
    write_wheel(tmp_path / "prepared.whl", documents)
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_modified_installed_document(tmp_path: Path) -> None:
    assemble(tmp_path)
    (tmp_path / "g/provenance/OpenXLA-LICENSE.txt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(tmp_path)


@pytest.mark.parametrize("artifact", [*ARTIFACTS, f"{OPENXLA}/LICENSE"])
def test_wrong_digest_even_when_all_document_copies_agree(tmp_path: Path, artifact: str) -> None:
    checkout = tmp_path / "checkout"
    digest = hashlib.sha256((CHECKOUT / artifact).read_bytes()).hexdigest().encode()
    replaced = 0
    for name in SOURCES:
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        original = (CHECKOUT / name).read_bytes()
        if name in materials.DOCUMENTS:
            replaced += original.count(digest)
            original = original.replace(digest, b"0" * 64)
        target.write_bytes(original)
    assert replaced == 1
    assemble(tmp_path, checkout)
    with pytest.raises(ValueError):
        verify(tmp_path, checkout)


def test_swapped_source_and_ptx_labels(tmp_path: Path) -> None:
    checkout = copy_checkout(tmp_path)
    notice = checkout / FIRTH / "README-kernel-provenance.md"
    original = notice.read_text(encoding="utf-8")
    swapped = original.replace("source: ", "temp: ").replace("PTX: ", "source: ").replace("temp: ", "PTX: ")
    notice.write_text(swapped, encoding="utf-8")
    assemble(tmp_path, checkout)
    with pytest.raises(ValueError):
        verify(tmp_path, checkout)


@pytest.mark.parametrize("archive", ["sdist", "raw.whl", "prepared.whl"])
@pytest.mark.parametrize(
    "invalid",
    [
        METADATA.replace(DESCRIPTION, (CHECKOUT / "README.md").read_bytes()),
        METADATA.replace(b"Project-URL:", b"Unrelated:"),
        METADATA.replace(b"text/markdown", b"text/plain"),
    ],
    ids=["checkout-guide", "missing-repository", "wrong-format"],
)
def test_release_requires_standalone_description(tmp_path: Path, archive: str, invalid: bytes) -> None:
    documents = assemble(tmp_path)
    if archive == "sdist":
        write_source(tmp_path, CHECKOUT, SOURCES, metadata=invalid)
    else:
        write_wheel(tmp_path / archive, documents, description=invalid)
    with pytest.raises(ValueError, match=r"description mismatch|repository link"):
        verify(tmp_path)
