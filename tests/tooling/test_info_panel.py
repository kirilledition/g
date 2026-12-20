"""Check joint INFO eligibility before freezing a shared physical Step 2 panel."""

from __future__ import annotations

import hashlib
import json
import stat
import typing

import pytest

from tests.tooling import test_variant_panel as fixture
from tooling.benchmark import info_panel, selection_receipt, variant_panel

if typing.TYPE_CHECKING:
    import sqlite3
    from pathlib import Path

HEADER = fixture.HEADER.rstrip(b"\n") + b"\tINFO\n"
THIRD = b"22\t3\tprivate_third\tT\tG\n"
EXCLUDED = b"22\t4\tprivate_excluded\tT\tG\n"
SOURCE = fixture.bgen(fixture.FIRST, fixture.SECOND, THIRD, EXCLUDED, fixture.LAST)


def row(key: bytes, value: bytes) -> bytes:
    return key.rstrip(b"\n") + b"\t" + value + b"\n"


# The two passing sets have equal sizes but differ at two alleles of the same ID.
LEFT = (
    HEADER
    + row(fixture.LAST, b"9e-1")
    + row(EXCLUDED, b"0")
    + row(fixture.SECOND, b"0.8999999761581421")
    + row(THIRD, b"0.90")
    + row(fixture.FIRST, b"1")
)
RIGHT = (
    HEADER
    + row(fixture.SECOND, b"1.0")
    + row(fixture.LAST, b"9.0E-01")
    + row(THIRD, b"1")
    + row(fixture.FIRST, b"0.8999999999999999")
    + row(EXCLUDED, b"0")
)


def arguments(
    directory: Path, *, threshold: str = "0.9", source: bytes = SOURCE, right: bytes | None = RIGHT
) -> list[str]:
    bgen = directory / "private_source.bgen"
    bgen.write_bytes(source)
    command = ["--bgen", str(bgen), "--min-info", threshold]
    for label, contents in (("Y2", LEFT), ("Y1", right)):
        if contents is None:
            continue
        keep = directory / f"private_{label}.keep"
        keep.write_bytes(f"private_subject_{label}\n".encode())
        table = directory / f"private_{label}.tsv"
        table.write_bytes(contents)
        command.extend(["--quality", label, str(keep), str(table)])
    return [*command, "--out", str(directory / "selection")]


def rejected(directory: Path, command: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        info_panel.main(command)
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "private_" not in captured.out + captured.err
    assert str(directory) not in captured.out + captured.err
    assert not (directory / "selection").exists()


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def test_intersection_uses_full_keys_and_preserves_bgen_order(tmp_path: Path) -> None:
    info_panel.main(arguments(tmp_path))
    output = tmp_path / "selection"
    keys = output / "selected.keys.tsv"
    receipt = output / "selection.json"
    expected = fixture.HEADER + THIRD + fixture.LAST
    assert keys.read_bytes() == expected
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert {path.name for path in output.iterdir()} == {keys.name, receipt.name}
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (keys, receipt))
    document = json.loads(receipt.read_bytes())
    assert document["schema_version"] == 1
    assert document["source_bgen_sha256"] == digest(SOURCE)
    assert document["min_info"] == 0.9
    assert document["source_variant_count"] == 5
    assert document["selected_variant_count"] == 2
    assert document["selected_keys_sha256"] == digest(expected)
    assert document["eligible_histogram"] == [1, 2, 2]
    assert [entry["label"] for entry in document["quality"]] == ["Y2", "Y1"]
    for entry, table in zip(document["quality"], (LEFT, RIGHT), strict=True):
        assert entry["table_sha256"] == digest(table)
        assert entry["sample_list_sha256"] == digest(f"private_subject_{entry['label']}\n".encode())
        assert entry["eligible_count"] == 3
    assert b"private_" not in receipt.read_bytes()
    sample = tmp_path / "source.sample"
    sample.write_bytes(fixture.SAMPLE)
    panel = tmp_path / "panel"
    variant_panel.build_panel(tmp_path / "private_source.bgen", sample, keys, panel)
    assert (panel / "panel.bgen").read_bytes() == fixture.bgen(THIRD, fixture.LAST)
    assert variant_panel.read_receipt(panel / "panel.json").keys_sha256 == document["selected_keys_sha256"]


def test_four_masks_have_distinct_evidence_even_when_tables_match(tmp_path: Path) -> None:
    command = arguments(tmp_path)
    for label, contents in (("Y3", LEFT), ("Y4", RIGHT.replace(row(THIRD, b"1"), row(THIRD, b"0")))):
        keep = tmp_path / f"private_{label}.keep"
        keep.write_text(f"private_subject_{label}\n")
        table = tmp_path / f"private_{label}.tsv"
        table.write_bytes(contents)
        command.extend(["--quality", label, str(keep), str(table)])
    info_panel.main(command)
    output = tmp_path / "selection"
    assert (output / "selected.keys.tsv").read_bytes() == fixture.HEADER + fixture.LAST
    document = json.loads((output / "selection.json").read_bytes())
    assert document["eligible_histogram"] == [1, 0, 2, 1, 1]
    assert [entry["eligible_count"] for entry in document["quality"]] == [3, 3, 3, 2]
    assert len({entry["sample_list_sha256"] for entry in document["quality"]}) == 4


def test_single_table_at_upper_boundary(tmp_path: Path) -> None:
    info_panel.main(arguments(tmp_path, threshold="1e+0", right=None))
    output = tmp_path / "selection"
    assert (output / "selected.keys.tsv").read_bytes() == fixture.HEADER + fixture.FIRST
    assert json.loads((output / "selection.json").read_bytes())["eligible_histogram"] == [4, 1]


def test_zero_threshold_keeps_zero_values(tmp_path: Path) -> None:
    info_panel.main(arguments(tmp_path, threshold="0"))
    assert (tmp_path / "selection/selected.keys.tsv").read_bytes() == (
        fixture.HEADER + fixture.FIRST + fixture.SECOND + THIRD + EXCLUDED + fixture.LAST
    )


@pytest.mark.parametrize(
    "value",
    [
        b"",
        b"NA",
        b"NaN",
        b"Inf",
        b"-Inf",
        b"1e309",
        b"-1e-400",
        b"1.00000000000000001",
        b"1e-400",
        b"-0.01",
        b"1.1",
        b"0.9_0",
        b" 0.9",
        b"0.9 ",
        b"private_bad",
    ],
)
@pytest.mark.parametrize("field", ["threshold", "table"])
def test_invalid_info_values(tmp_path: Path, value: bytes, field: str, capsys: pytest.CaptureFixture[str]) -> None:
    if field == "threshold":
        command = arguments(tmp_path, threshold=value.decode())
    else:
        command = arguments(tmp_path, right=RIGHT.replace(row(EXCLUDED, b"0"), row(EXCLUDED, value)))
    rejected(tmp_path, command, capsys)


@pytest.mark.parametrize(
    "right",
    [
        RIGHT.replace(b"ALLELE1", b"ALLELE0"),
        RIGHT.replace(b"\tINFO\n", b"\tINFO\tN\n"),
        RIGHT.replace(b"\t", b" "),
        RIGHT.replace(row(EXCLUDED, b"0"), b""),
        RIGHT.replace(row(EXCLUDED, b"0"), row(fixture.FIRST, b"0")),
        RIGHT + row(EXCLUDED, b"0"),
        RIGHT.replace(b"private_excluded", b"private_unknown"),
        RIGHT.replace(b"private_excluded", b"\xff"),
        RIGHT.replace(EXCLUDED.rstrip(), EXCLUDED.rstrip().replace(b"T\tG", b"G\tT")),
        RIGHT.replace(b"22\t4\t", b"22\t04\t"),
        RIGHT.replace(b"5\t4294967295", b"05\t4294967295"),
        RIGHT.replace(b"\t0\n", b"\t0\tprivate_extra\n"),
        RIGHT + b"\n",
    ],
    ids=[
        "header",
        "extra-column",
        "spaces",
        "missing",
        "duplicate-replacement",
        "duplicate",
        "unknown",
        "encoding",
        "swapped",
        "position",
        "chromosome",
        "extra-field",
        "blank",
    ],
)
def test_all_source_sites_are_required_even_below_threshold(
    tmp_path: Path, right: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    rejected(tmp_path, arguments(tmp_path, right=right), capsys)


@pytest.mark.parametrize(
    "source",
    [SOURCE[:-1], SOURCE + b"trailing", fixture.bgen(fixture.FIRST, fixture.SECOND, THIRD, EXCLUDED, EXCLUDED)],
    ids=["truncated", "trailing", "duplicate"],
)
def test_reject_inconsistent_bgen(tmp_path: Path, source: bytes, capsys: pytest.CaptureFixture[str]) -> None:
    rejected(tmp_path, arguments(tmp_path, source=source), capsys)


def test_disjoint_eligible_sets_are_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    right = RIGHT.replace(row(THIRD, b"1"), row(THIRD, b"0")).replace(
        row(fixture.LAST, b"9.0E-01"), row(fixture.LAST, b"0")
    )
    rejected(tmp_path, arguments(tmp_path, right=right), capsys)


@pytest.mark.parametrize("label", ["Y2", "", "private label", "private\tlabel"])
def test_quality_labels_are_distinct_tokens(tmp_path: Path, label: str, capsys: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    command[command.index("Y1")] = label
    rejected(tmp_path, command, capsys)


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_reject_reused_quality_table(tmp_path: Path, alias: str, capsys: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    original = tmp_path / "private_Y2.tsv"
    other = tmp_path / "private_alias.tsv"
    if alias == "hardlink":
        other.hardlink_to(original)
    elif alias == "symlink":
        other.symlink_to(original)
    else:
        other = original
    command[command.index(str(tmp_path / "private_Y1.tsv"))] = str(other)
    rejected(tmp_path, command, capsys)


@pytest.mark.parametrize("missing", [False, True])
def test_require_sample_list(tmp_path: Path, capsys: pytest.CaptureFixture[str], *, missing: bool) -> None:
    command = arguments(tmp_path)
    keep = tmp_path / "private_Y1.keep"
    if missing:
        command[command.index(str(keep))] = str(tmp_path / "private_missing.keep")
    else:
        keep.write_bytes(b"")
    rejected(tmp_path, command, capsys)


@pytest.mark.parametrize("name", ["private_source.bgen", "private_Y1.keep", "private_Y2.tsv"])
def test_input_change_before_publication_discards_selection(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    command = arguments(tmp_path)
    write_selection = info_panel.write_selection

    def change_input(connection: sqlite3.Connection, count: int, output: Path) -> list[int]:
        histogram = write_selection(connection, count, output)
        with (tmp_path / name).open("ab") as stream:
            stream.write(b"changed")
        return histogram

    monkeypatch.setattr(info_panel, "write_selection", change_input)
    rejected(tmp_path, command, capsys)
    assert (tmp_path / name).read_bytes().endswith(b"changed")


def test_existing_output_is_preserved(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    output = tmp_path / "selection"
    output.mkdir()
    marker = output / "selection.json"
    marker.write_text("previous")
    with pytest.raises(SystemExit) as error:
        info_panel.main(command)
    assert error.value.code == 2
    assert "private_" not in capsys.readouterr().err
    assert list(output.iterdir()) == [marker]
    assert marker.read_text() == "previous"


@pytest.mark.parametrize("option", ["--bgen", "--min-info", "--out", "--unrecognized"])
def test_no_ambiguous_options(tmp_path: Path, option: str, capsys: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    value = command[command.index(option) + 1] if option in command else "private_unknown"
    rejected(tmp_path, [*command, option, value], capsys)


@pytest.mark.parametrize("other", ["private_Y2.keep", "private_Y1.tsv", "private_source.bgen"])
def test_reject_reused_input(tmp_path: Path, other: str, capsys: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    alias = tmp_path / "private_alias"
    alias.hardlink_to(tmp_path / other)
    command[command.index(str(tmp_path / "private_Y1.keep"))] = str(alias)
    rejected(tmp_path, command, capsys)


def test_reject_blank_list(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    command = arguments(tmp_path)
    (tmp_path / "private_Y2.keep").write_bytes(b" \r\n\t")
    rejected(tmp_path, command, capsys)


def test_selected_chromosomes_form_contiguous_blocks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = fixture.bgen(fixture.FIRST, fixture.SECOND, fixture.LAST, THIRD, EXCLUDED)
    rejected(tmp_path, arguments(tmp_path, source=source, threshold="0"), capsys)


def test_reject_mixed_source_spelling_even_at_excluded_site(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = fixture.bgen(fixture.FIRST, fixture.SECOND, THIRD, EXCLUDED.replace(b"22", b"05"), fixture.LAST)
    command = arguments(tmp_path, source=source)
    for label in ("Y1", "Y2"):
        table = tmp_path / f"private_{label}.tsv"
        table.write_bytes(table.read_bytes().replace(EXCLUDED.rstrip(), EXCLUDED.rstrip().replace(b"22", b"5")))
    rejected(tmp_path, command, capsys)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", True),
        ("min_info", 0),
        ("min_info", False),
        ("min_info", 1.1),
        ("min_info", None),
        ("min_info", float("nan")),
        ("quality", []),
        ("quality", [{}]),
        ("source_bgen_sha256", "0" * 64),
        ("source_variant_count", 5.0),
        ("selected_keys_sha256", "0" * 64),
        ("selected_variant_count", 3),
        ("eligible_histogram", [2, 3]),
        ("eligible_histogram", [True, 2, 2]),
        ("eligible_histogram", [2, 1, 2]),
        ("eligible_histogram", [-1, 4, 2]),
        ("eligible_histogram", [0, 2, 2]),
        ("extra", "private_field"),
    ],
)
def test_reject_inconsistent_pinned_receipt(tmp_path: Path, field: str, value: object) -> None:
    info_panel.main(arguments(tmp_path))
    path = tmp_path / "selection/selection.json"
    document = json.loads(path.read_bytes())
    keys = document["selected_keys_sha256"]
    document[field] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        selection_receipt.verify_selection(path, digest(path.read_bytes()), digest(SOURCE), 5, keys, 2)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("label", "Y2"),
        ("label", "invalid label"),
        ("table_sha256", "?"),
        ("sample_list_sha256", "N"),
        ("eligible_count", 1),
        ("eligible_count", 5),
        ("eligible_count", 2),
    ],
)
def test_reject_inconsistent_quality_summary(tmp_path: Path, field: str, value: object) -> None:
    info_panel.main(arguments(tmp_path))
    path = tmp_path / "selection/selection.json"
    document = json.loads(path.read_bytes())
    document["quality"][1][field] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        selection_receipt.verify_selection(
            path, digest(path.read_bytes()), digest(SOURCE), 5, document["selected_keys_sha256"], 2
        )


def test_pinned_selection_uses_exact_source(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    info_panel.main(arguments(tmp_path))
    sample = tmp_path / "private_source.sample"
    sample.write_bytes(fixture.SAMPLE)
    receipt = tmp_path / "selection/selection.json"
    panel = tmp_path / "panel"
    source = tmp_path / "private_source.bgen"
    command = [
        "--bgen",
        str(source),
        "--sample",
        str(sample),
        "--keys",
        str(tmp_path / "selection/selected.keys.tsv"),
        "--selection-sha256",
        digest(receipt.read_bytes()),
        "--out",
        str(panel),
    ]
    source.write_bytes(fixture.bgen(fixture.FIRST, fixture.SECOND, THIRD, EXCLUDED, fixture.LAST, compressed=False))
    with pytest.raises(SystemExit) as error:
        variant_panel.main(command)
    assert error.value.code == 2
    assert "private_" not in capsys.readouterr().err
    assert not panel.exists()
    source.write_bytes(SOURCE)
    variant_panel.main(command)
    assert (panel / "selection.json").read_bytes() == receipt.read_bytes()
    assert variant_panel.read_receipt(panel / "panel.json").schema_version == 3
    (panel / "selection.json").write_bytes(receipt.read_bytes() + b" ")
    with pytest.raises(ValueError):
        variant_panel.read_receipt(panel / "panel.json")


def test_impossible_histogram_despite_correct_sum(tmp_path: Path) -> None:
    """A site cannot pass in three sets if only two sets have any extra passes."""
    info_panel.main(arguments(tmp_path))
    path = tmp_path / "selection/selection.json"
    document = json.loads(path.read_bytes())
    document["selected_variant_count"] = 1
    document["eligible_histogram"] = [1, 2, 0, 1, 1]
    document["quality"] = [
        dict(document["quality"][0], label=f"trait{index}", eligible_count=count)
        for index, count in enumerate([4, 3, 1, 1])
    ]
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="cannot produce"):
        selection_receipt.verify_selection(
            path, digest(path.read_bytes()), digest(SOURCE), 5, document["selected_keys_sha256"], 1
        )
