"""Exercise the dosage selector with a stand-in for the native streaming decoder."""

from __future__ import annotations

import hashlib
import json
import stat
import struct
import typing

import pytest

from tests.tooling import test_bgen_counts as counts
from tests.tooling import test_variant_panel as fixture
from tooling.benchmark import dosage_panel, variant_panel
from tooling.workbench import preflight

if typing.TYPE_CHECKING:
    from pathlib import Path

SAMPLE = b"ID_1 ID_2 missing\n0 0 0\n" + b"".join(f"family private_{index} 0\n".encode() for index in range(5))
FIRST = b"22\t123\tprivate_rsid\tAA\tT\n"
SECOND = b"22\t123\tprivate_rsid\tAA\tG\n"
LAST = b"22\t127\tprivate_rsid\tAA\tT\n"
# The two leading records differ only in ALT. The decoder mock supplies the statistics.
SOURCE = counts.bgen(*(counts.probability_block(counts.ALL_PRESENT) for _ in range(5))).replace(
    counts.METADATA.replace(struct.pack("<I", 123), struct.pack("<I", 124), 1), counts.METADATA[:-1] + b"G", 1
)
LEFT = b"0\t3\t0.8999999761581421\n1\t3\t1\n2\t2\t0\n3\t0\tNA\n4\t3\t1\n"
RIGHT = b"0\t3\t1\n1\t3\t1\n2\t2\tNA\n3\t3\t1\n4\t3\t0\n"


def keep(indices: tuple[int, ...]) -> bytes:
    return b"".join(f"family\tprivate_{index}\n".encode() for index in indices)


def arguments(directory: Path, *, threshold: str = "0.9", right: bytes = RIGHT, after: str = "") -> list[str]:
    """Use a real subprocess to exercise physical row selection, EOF and exit status."""
    source = directory / "private_source.bgen"
    source.write_bytes(SOURCE)
    sample = directory / "private_source.sample"
    sample.write_bytes(SAMPLE)
    decoder = directory / "private_decoder"
    decoder.write_text(
        f"""#!/usr/bin/env python3
import os
import sys
from pathlib import Path

assert len(sys.argv) == 2 and Path(sys.argv[1]).name == "private_source.bgen"
assert not {{"HOME", "XDG_CACHE_HOME"}}.intersection(os.environ)
responses = {{b"0\\n2\\n4\\n": {LEFT!r}, b"1\\n2\\n3\\n": {right!r}}}
indices = sys.stdin.buffer.read()
with Path(sys.argv[1]).with_name("received").open("ab") as log:
    log.write(indices + b"\\n")
sys.stdout.buffer.write(responses.get(indices, {right!r}))
{after}
""",
        encoding="ascii",
    )
    decoder.chmod(0o700)
    command = ["--bgen", str(source), "--sample", str(sample), "--decoder", str(decoder), "--min-info", threshold]
    for label, indices in counts.SELECTION.indices.items():
        if label != "same":
            path = directory / f"private_{label}.keep"
            path.write_bytes(keep(indices))
            command.extend(["--keep", label, str(path)])
    return [*command, "--out", str(directory / "selection")]


def rejected(directory: Path, command: list[str], capture: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        dosage_panel.main(command)
    assert error.value.code == 2
    captured = capture.readouterr()
    assert "private_" not in captured.err + captured.out
    assert str(directory) not in captured.err + captured.out
    assert not (directory / "selection").exists()


def digest(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


def test_same_size_masks_bind_indices_and_preserve_alleles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    dosage_panel.main(arguments(tmp_path))
    assert (tmp_path / "received").read_bytes() == b"0\n2\n4\n\n1\n2\n3\n\n"
    output = tmp_path / "selection"
    keys = output / "selected.keys.tsv"
    receipt = output / "selection.json"
    assert keys.read_bytes() == fixture.HEADER + SECOND
    assert {path.name for path in output.iterdir()} == {keys.name, receipt.name}
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (keys, receipt))
    assert b"private_" not in receipt.read_bytes()
    document = json.loads(receipt.read_bytes())
    assert document["schema_version"] == 2
    assert document["source_bgen_sha256"] == digest(SOURCE)
    assert document["source_sample_sha256"] == digest(SAMPLE)
    assert document["source_sample_count"] == 5
    assert document["decoder_sha256"] == digest((tmp_path / "private_decoder").read_bytes())
    assert document["metric"] == "g_dosage_variance_f32"
    assert document["undefined_info"] == "exclude"
    assert document["min_info"] == 0.9
    assert document["eligible_histogram"] == [1, 3, 1]
    assert document["selected_keys_sha256"] == digest(keys.read_bytes())
    normalized = LEFT.replace(b"0.8999999761581421", b"0.89999997615814209")
    for entry, label, rows, eligible in zip(
        document["quality"], ("left", "right"), (normalized, RIGHT), (2, 3), strict=True
    ):
        indices = counts.SELECTION.indices[label]
        assert entry == {
            "label": label,
            "sample_list_sha256": digest(keep(indices)),
            "sample_set_fingerprint": preflight.fingerprint_sample_set(counts.SAMPLES, indices),
            "sample_count": 3,
            "table_sha256": digest(rows),
            "eligible_count": eligible,
            "undefined_count": 1,
        }
    panel = tmp_path / "panel"
    variant_panel.build_panel(
        tmp_path / "private_source.bgen",
        tmp_path / "private_source.sample",
        keys,
        panel,
        selection_sha256=digest(receipt.read_bytes()),
    )
    assert variant_panel.read_receipt(panel / "panel.json").expected_variant_count == 1


@pytest.mark.parametrize(
    ("threshold", "selected"),
    [("0", FIRST + SECOND + LAST), ("0.8999999761581421", FIRST + SECOND), ("1", SECOND)],
)
def test_inclusive_cutoff_never_selects_undefined(tmp_path: Path, threshold: str, selected: bytes) -> None:
    dosage_panel.main(arguments(tmp_path, threshold=threshold))
    assert (tmp_path / "selection/selected.keys.tsv").read_bytes() == fixture.HEADER + selected


@pytest.mark.parametrize(
    "right",
    [
        RIGHT.replace(b"0\t3\t1", b"1\t3\t1"),
        RIGHT.replace(b"0\t3\t1", b"0\t4\t1"),
        RIGHT.replace(b"0\t3\t1", b"0\t0\t0"),
        RIGHT.replace(b"0\t3\t1", b"0\t3\tNaN"),
        RIGHT.replace(b"0\t3\t1", b"0\t3\t0.9"),
        RIGHT.replace(b"0\t3\t1", b"0\t3\t1.5"),
        RIGHT.replace(b"0\t3\t1", b"0\t3\t1\tprivate_extra"),
        RIGHT.replace(b"0\t3\t1", b"0\t3\t\xff"),
        RIGHT.replace(b"1\t3\t1", b"1\t3\t0"),
        RIGHT[:-1],
        RIGHT[:-6],
        RIGHT + b"5\t3\t1\n",
    ],
    ids=[
        "ordinal",
        "count",
        "zero-called",
        "nan",
        "rounded",
        "range",
        "extra",
        "encoding",
        "empty",
        "lf",
        "short",
        "long",
    ],
)
def test_require_one_valid_decoder_row_per_site(
    tmp_path: Path, right: bytes, capfd: pytest.CaptureFixture[str]
) -> None:
    rejected(tmp_path, arguments(tmp_path, right=right), capfd)


def test_complete_output_with_decoder_failure_is_private(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path, after='print("private_error", file=sys.stderr)\nsys.exit(7)')
    rejected(tmp_path, command, capfd)


def test_keep_file_changed_during_execution(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path, after='Path(sys.argv[1]).with_name("private_left.keep").write_bytes(b"changed")')
    rejected(tmp_path, command, capfd)
    assert (tmp_path / "private_left.keep").read_bytes() == b"changed"


@pytest.mark.parametrize(
    "source",
    [SOURCE.replace(counts.METADATA[:-1] + b"G", counts.METADATA), SOURCE[:-1], SOURCE + b"extra"],
    ids=["duplicate-key", "truncated", "trailing"],
)
def test_invalid_source_prevents_decoding(tmp_path: Path, source: bytes, capfd: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    (tmp_path / "private_source.bgen").write_bytes(source)
    rejected(tmp_path, command, capfd)
    assert not (tmp_path / "received").exists()


@pytest.mark.parametrize(
    "contents",
    [
        b"",
        keep((1, 1, 3)),
        keep((3, 2, 1)),
        keep((0, 2, 4)),
        keep((1, 2, 5)),
        keep((1, 2, 3)).replace(b"family", b"other", 1),
        keep((1, 2, 3)).replace(b"\t", b" "),
        b"FID\tIID\n" + keep((1, 2, 3)),
        keep((1, 2, 3)) + b"\n",
    ],
    ids=["empty", "duplicate", "order", "same-mask", "unknown", "family", "delimiter", "header", "blank"],
)
def test_validate_membership_in_oxford_order(
    tmp_path: Path, contents: bytes, capfd: pytest.CaptureFixture[str]
) -> None:
    command = arguments(tmp_path)
    (tmp_path / "private_right.keep").write_bytes(contents)
    rejected(tmp_path, command, capfd)


@pytest.mark.parametrize("option", ["--decoder", "--sample", "--min-info", "--out", "--bgen", "--unknown"])
def test_singleton_options(tmp_path: Path, option: str, capfd: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    value = command[command.index(option) + 1] if option in command else "private_unknown"
    rejected(tmp_path, [*command, option, value], capfd)


def test_duplicate_label(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    command[command.index("right")] = "left"
    rejected(tmp_path, command, capfd)


def test_alias_keep_file(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    alias = tmp_path / "private_alias"
    alias.hardlink_to(tmp_path / "private_left.keep")
    command[command.index(str(tmp_path / "private_right.keep"))] = str(alias)
    rejected(tmp_path, command, capfd)
