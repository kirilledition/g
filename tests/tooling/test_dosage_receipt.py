"""Verify dosage INFO evidence independently of the native decoder."""

from __future__ import annotations

import json
import typing

import pytest

from tests.tooling import test_info_panel as fixture
from tests.tooling import test_variant_panel as panel
from tooling.benchmark import selection_receipt, variant_panel
from tooling.workbench import manifest

if typing.TYPE_CHECKING:
    from pathlib import Path

KEYS = panel.HEADER + fixture.THIRD + panel.LAST


def evidence() -> dict[str, manifest.JsonValue]:
    """Model two equal-size masks each excluding two undefined sites at a zero cutoff."""
    return {
        "schema_version": 2,
        "source_bgen_sha256": fixture.digest(fixture.SOURCE),
        "source_variant_count": 5,
        "source_sample_sha256": fixture.digest(panel.SAMPLE),
        "source_sample_count": 2,
        "decoder_sha256": "a" * 64,
        "metric": "g_dosage_variance_f32",
        "undefined_info": "exclude",
        "min_info": 0,
        "eligible_histogram": [1, 2, 2],
        "selected_variant_count": 2,
        "selected_keys_sha256": fixture.digest(KEYS),
        "quality": [
            {
                "label": label,
                "sample_list_sha256": fixture.digest(label.encode()),
                "table_sha256": fixture.digest(table),
                "eligible_count": 3,
                "sample_count": 1,
                "sample_set_fingerprint": fingerprint,
                "undefined_count": 2,
            }
            for label, table, fingerprint in [("Y1", fixture.LEFT, "b" * 64), ("Y2", fixture.RIGHT, "c" * 64)]
        ],
    }


def verify(directory: Path, document: dict[str, manifest.JsonValue]) -> None:
    path = directory / "selection.json"
    path.write_text(json.dumps(document))
    selection_receipt.verify_selection(
        path,
        fixture.digest(path.read_bytes()),
        fixture.digest(fixture.SOURCE),
        5,
        fixture.digest(KEYS),
        2,
        source_sample_sha256=fixture.digest(panel.SAMPLE),
        source_sample_count=2,
    )


def test_panel_pins_oxford_order_without_embedded_identifiers(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps(evidence()))
    digest = fixture.digest(selection.read_bytes())
    source = tmp_path / "source.bgen"
    source.write_bytes(fixture.SOURCE)
    keys = tmp_path / "selected.keys.tsv"
    keys.write_bytes(KEYS)
    sample = tmp_path / "source.sample"
    lines = panel.SAMPLE.splitlines(keepends=True)
    sample.write_bytes(b"".join([*lines[:2], lines[3], lines[2]]))
    output = tmp_path / "panel"
    with pytest.raises(ValueError, match="Oxford SAMPLE"):
        variant_panel.build_panel(source, sample, keys, output, selection_sha256=digest)
    assert not output.exists()
    sample.write_bytes(panel.SAMPLE)
    variant_panel.build_panel(source, sample, keys, output, selection_sha256=digest)
    receipt = output / "panel.json"
    assert variant_panel.read_receipt(receipt).selection_sha256 == digest
    document = json.loads(receipt.read_bytes())
    document["sample_sha256"] = "f" * 64
    receipt.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Oxford SAMPLE"):
        variant_panel.read_receipt(receipt)


def test_dosage_receipt_requires_panel_sample_identity(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(evidence()))
    with pytest.raises(ValueError, match="Oxford SAMPLE"):
        selection_receipt.verify_selection(
            path, fixture.digest(path.read_bytes()), fixture.digest(fixture.SOURCE), 5, fixture.digest(KEYS), 2
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 1),
        ("schema_version", 3),
        ("metric", "posterior"),
        ("undefined_info", "zero"),
        ("source_sample_count", 3),
        ("source_sample_count", 2.0),
        ("source_sample_sha256", "1" * 64),
        ("decoder_sha256", "A" * 64),
        ("eligible_histogram", [2, 1, 2]),
    ],
)
def test_invalid_dosage_receipt(tmp_path: Path, field: str, value: manifest.JsonValue) -> None:
    document = evidence()
    document[field] = value
    with pytest.raises(ValueError):
        verify(tmp_path, document)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("label", "Y2"),
        ("sample_count", False),
        ("sample_count", 0),
        ("sample_count", 3),
        ("sample_set_fingerprint", "c" * 64),
        ("sample_set_fingerprint", "D" * 64),
        ("sample_set_fingerprint", "d" * 63),
        ("undefined_count", True),
        ("undefined_count", 2.0),
        ("undefined_count", -1),
        ("undefined_count", 3),
        ("eligible_count", 1),
        ("table_sha256", ""),
        ("extra", 1),
    ],
)
def test_invalid_dosage_mask(tmp_path: Path, field: str, value: manifest.JsonValue) -> None:
    document = evidence()
    document["min_info"] = 0.9
    quality = document["quality"]
    assert isinstance(quality, list)
    manifest.mapping(quality[0], "quality")[field] = value
    with pytest.raises(ValueError):
        verify(tmp_path, document)


def test_only_zero_cutoff_requires_retaining_every_defined_value(tmp_path: Path) -> None:
    document = evidence()
    quality = document["quality"]
    assert isinstance(quality, list)
    manifest.mapping(quality[0], "quality")["undefined_count"] = 0
    with pytest.raises(ValueError, match="zero cutoff"):
        verify(tmp_path, document)
    document["min_info"] = 0.9
    verify(tmp_path, document)
