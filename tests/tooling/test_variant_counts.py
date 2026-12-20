"""End-to-end checks of the private per-variant denominator audit."""

from __future__ import annotations

import hashlib
import json
import stat
import struct
import typing
from pathlib import Path

import pytest

from tests.tooling import test_native_counts as fixture
from tests.tooling import test_variant_panel as panel
from tooling.benchmark import native_counts, variant_counts

if typing.TYPE_CHECKING:
    import collections.abc

COUNTS = {"first": (5, 4, 3), "second": (5, 3, 4)}
HEADER = "CHROM GENPOS ID ALLELE0 ALLELE1 A1FREQ INFO N TEST BETA SE CHISQ LOG10P EXTRA\n"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bgen() -> bytes:
    """Encode six diploid samples and a distinct missing-call mask at each variant."""
    result = struct.pack("<IIII4sI", 20, 20, 3, 6, b"bgen", 8)
    for position, missing in enumerate(((), (2, 5), (0, 2))):
        result += b"".join(panel.sized(token, 2) for token in (b"private_snp", b"site", b"22"))
        result += struct.pack("<IH", position, 2) + panel.sized(b"D", 4) + panel.sized(b"d", 4)
        descriptors = bytes(130 if index in missing else 2 for index in range(6))
        probabilities = b"".join(b"\0\0" if index in missing else b"\xff\0" for index in range(6))
        result += panel.sized(struct.pack("<IHBB", 6, 2, 2, 2) + descriptors + bytes([0, 8]) + probabilities, 4)
    return result


def arguments(
    root: Path,
    *,
    with_header: bool = False,
    native_first: tuple[int, ...] = COUNTS["first"],
    reference_first: tuple[int, ...] = COUNTS["first"],
) -> list[str]:
    """The two masks have the same size and the same histogram of variant counts."""
    source = root / "panel.bgen"
    source.write_bytes(bgen())
    sample = root / "panel.sample"
    sample.write_text("ID_1 ID_2\n0 0\n" + "".join(f"family {index}\n" for index in range(6)))
    phenotypes = root / "traits.tsv"
    phenotypes.write_text(
        "FID\tIID\tfirst\tsecond\n"
        + "".join(
            f"family\t{index}\t{'NA' if index == 5 else index + 1}\t{'NA' if index == 0 else index}\n"
            for index in reversed(range(6))
        )
    )
    changes: dict[str, object] = {
        "bgen": {"size": source.stat().st_size, "content_hash_algorithm": "opened-file-identity"}
    }
    for name, path in (("sample", sample), ("phenotype_file", phenotypes)):
        changes[name] = {
            "size": path.stat().st_size,
            "content_sha256": digest(path),
            "content_hash_algorithm": "sha256",
        }
    native = root / "native"
    command = [
        "--bgen",
        str(source),
        "--sample",
        str(sample),
        "--phenotypes",
        str(phenotypes),
        "--traits",
        "first",
        "second",
        "--native",
        str(native),
        "--out",
        str(root / "audit"),
    ]
    for trait, indices in fixture.BOTH.indices.items():
        fixture.write_output(native, trait, changes=changes, counts=native_first if trait == "first" else COUNTS[trait])
        counts = reference_first if trait == "first" else COUNTS[trait]
        reference = root / f"result_{trait}.regenie"
        reference.write_text(
            HEADER
            + "".join(f"22 {position} site D d 0.5 1 {count} ADD 0 1 0 0 NA\n" for position, count in enumerate(counts))
        )
        identifiers = root / f"result_{trait}.regenie.ids"
        identifiers.write_text(
            (f"{trait}\tNA\n" if with_header else "") + "".join(f"family\t{index}\n" for index in indices)
        )
        command.extend(["--ids", trait, str(identifiers)])
    for trait in reversed(COUNTS):
        command.extend(["--reference", trait, str(root / f"result_{trait}.regenie")])
    if with_header:
        command.append("--ids-with-header")
    return command


def reject(command: list[str], captured: pytest.CaptureFixture[str]) -> None:
    output = Path(command[command.index("--out") + 1])
    with pytest.raises(SystemExit) as error:
        variant_counts.main(command)
    assert error.value.code == 2
    assert not output.exists()
    messages = captured.readouterr()
    assert not messages.out
    for private in (str(output.parent), "private_", "family", "result_first.regenie"):
        assert private not in messages.err


@pytest.mark.parametrize("with_header", [False, True])
def test_summary_binds_masks_order_and_input_digests(tmp_path: Path, *, with_header: bool) -> None:
    command = arguments(tmp_path, with_header=with_header)
    if with_header:
        command.extend(["--bgen-sha256", digest(tmp_path / "panel.bgen")])
    variant_counts.main(command)
    directory = tmp_path / "audit"
    summary = directory / "summary.json"
    assert list(directory.iterdir()) == [summary]
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(summary.stat().st_mode) == 0o600
    content = summary.read_text()
    assert str(tmp_path) not in content and "family" not in content and "private_snp" not in content
    report = json.loads(content)
    assert report["schema_version"] == 1 and report["status"] == "passed"
    assert report["scope"] == "ordered_variant_counts"
    assert report["bgen_sha256_pinned"] is with_header
    assert report["native_bgen_content_verified"] is False
    assert report["reference_run_provenance_verified"] is False
    assert report["ids_with_header"] is with_header
    assert report["selection"] == fixture.BOTH.summary()
    assert report["sha256"] == {
        "inputs": {
            "bgen": digest(tmp_path / "panel.bgen"),
            "sample": digest(tmp_path / "panel.sample"),
            "phenotype_file": digest(tmp_path / "traits.tsv"),
        },
        "native_manifests": sorted(digest(path) for path in (tmp_path / "native").glob("*.run/run_manifest.json")),
        "references": {trait: digest(tmp_path / f"result_{trait}.regenie") for trait in COUNTS},
        "ids": {trait: digest(tmp_path / f"result_{trait}.regenie.ids") for trait in COUNTS},
    }
    for trait, counts in COUNTS.items():
        stream = "CHROM\tGENPOS\tID\tALLELE0\tALLELE1\tN\n" + "".join(
            f"22\t{position}\tsite\tD\td\t{count}\n" for position, count in enumerate(counts)
        )
        assert report["counts"][trait] == {
            "variants": 3,
            "min_n": 3,
            "max_n": 5,
            "incomplete_variants": 2,
            "missing_calls": 3,
            "ordered_keys_n_sha256": hashlib.sha256(stream.encode()).hexdigest(),
        }
    with pytest.raises(SystemExit) as error:
        variant_counts.main(command)
    assert error.value.code == 2 and summary.read_text() == content


@pytest.mark.parametrize("source", ["native", "reference", "both"])
def test_matching_histograms_are_insufficient(tmp_path: Path, capsys: pytest.CaptureFixture[str], source: str) -> None:
    command = arguments(
        tmp_path,
        native_first=COUNTS["first" if source == "reference" else "second"],
        reference_first=COUNTS["first" if source == "native" else "second"],
    )
    reject(command, capsys)


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        (" D d ", " d D "),
        (" site ", " private_identifier "),
        ("GENPOS", "POS"),
        (" ADD ", " DOM "),
        (" 4 ADD", " 04 ADD"),
        (" 4 ADD", " 4.0 ADD"),
        (" 4 ADD", " 6 ADD"),
        ("22 1 site", "22 0 site"),
        ("22 2 site D d 0.5 1 3 ADD 0 1 0 0 NA\n", ""),
    ],
)
def test_wrong_reference_key_format_or_coverage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], original: str, replacement: str
) -> None:
    command = arguments(tmp_path)
    reference = tmp_path / "result_first.regenie"
    assert original in reference.read_text()
    reference.write_text(reference.read_text().replace(original, replacement, 1))
    reject(command, capsys)


@pytest.mark.parametrize("same_suffix", [False, True])
def test_matching_contents_under_crossed_pair_names_are_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *, same_suffix: bool
) -> None:
    command = arguments(tmp_path)
    # Wrong trait suffix on both files, or an IDs file from a different prefix.
    suffixes = (".ids",) if same_suffix else ("", ".ids")
    for suffix in suffixes:
        original = tmp_path / f"result_first.regenie{suffix}"
        moved = original.rename(tmp_path / f"other_{'first' if same_suffix else 'second'}.regenie{suffix}")
        command[command.index(str(original))] = str(moved)
    reject(command, capsys)


@pytest.mark.parametrize("flag", ["--ids", "--reference", "--traits", "--bgen", "--bgen-sha256"])
def test_duplicate_assignments_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str) -> None:
    command = arguments(tmp_path)
    if flag == "--bgen-sha256":
        command.extend([flag, digest(tmp_path / "panel.bgen")])
    start = command.index(flag)
    length = 2 if flag in {"--bgen", "--bgen-sha256"} else 3
    reject(command + command[start : start + length], capsys)


def test_wrong_pin_and_reordered_ids_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    reject([*command, "--bgen-sha256", "f" * 64], capsys)
    identifiers = tmp_path / "result_first.regenie.ids"
    identifiers.write_text("".join(reversed(identifiers.read_text().splitlines(keepends=True))))
    reject(command, capsys)


@pytest.mark.parametrize("name", ["panel.bgen", "result_first.regenie.ids", "native/first.run/run_manifest.json"])
def test_input_replaced_mid_comparison_is_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    command = arguments(tmp_path)
    original = native_counts.iter_rows
    path = tmp_path / name
    original_inode = path.stat().st_ino

    def replace_after_scan(parts: tuple[Path, ...]) -> collections.abc.Iterator[native_counts.NativeRow]:
        yield from original(parts)
        if path.stat().st_ino != original_inode:
            return
        replacement = tmp_path / "private_replacement"
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)

    monkeypatch.setattr(native_counts, "iter_rows", replace_after_scan)
    reject(command, capsys)


def test_duplicate_physical_site_stops_before_native_scan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    command = arguments(tmp_path)
    source = tmp_path / "panel.bgen"
    position = b"22" + struct.pack("<IH", 2, 2)
    assert source.read_bytes().count(position) == 1
    source.write_bytes(source.read_bytes().replace(position, b"22" + struct.pack("<IH", 0, 2)))

    def unexpected_scan(*args: object, **kwargs: object) -> typing.Never:
        pytest.fail("Duplicate source key reached native comparison.")

    monkeypatch.setattr(native_counts, "validate_native", unexpected_scan)
    reject(command, capsys)


def test_aliased_input_and_nested_receipt_are_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    nested = command.copy()
    nested[nested.index("--out") + 1] = str(tmp_path / "native/audit")
    reject(nested, capsys)
    (tmp_path / "native/extra.log").hardlink_to(tmp_path / "result_first.regenie.ids")
    reject(command, capsys)
