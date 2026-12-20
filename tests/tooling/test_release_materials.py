"""Compare the release documents with their original sources across all packaging steps."""

from __future__ import annotations

import hashlib
import shutil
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
SOURCES = [*materials.DOCUMENTS, *ARTIFACTS]


def write_source(root: Path, checkout: Path, members: list[str]) -> None:
    with tarfile.open(root / "g-0.1.0.tar.gz", "w:gz") as archive:
        for name in members:
            archive.add(checkout / name, arcname=f"g-0.1.0/{name}")


def write_wheel(path: Path, documents: dict[str, bytes]) -> None:
    metadata = "g-0.1.0.dist-info"
    members = {f"g/provenance/{name}": content for name, content in documents.items()}
    members[f"{metadata}/sboms/g.cyclonedx.json"] = b"{}"
    with zipfile.ZipFile(path, "w") as archive:
        lines: list[str] = []
        for name, content in members.items():
            archive.writestr(name, content)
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


@pytest.mark.parametrize("missing", ["CITATION.cff", f"{FIRTH}/firth_components_kernel.cu"])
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
    checkout = tmp_path / "checkout"
    for name in SOURCES:
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CHECKOUT / name, target)
    notice = checkout / FIRTH / "README-kernel-provenance.md"
    original = notice.read_text(encoding="utf-8")
    swapped = original.replace("source: ", "temp: ").replace("PTX: ", "source: ").replace("temp: ", "PTX: ")
    notice.write_text(swapped, encoding="utf-8")
    assemble(tmp_path, checkout)
    with pytest.raises(ValueError):
        verify(tmp_path, checkout)
