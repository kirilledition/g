"""Select a common list of Step 2 keys from complete per-sample-set INFO tables."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import decimal
import json
import os
import re
import sqlite3
import tempfile
from pathlib import Path

from tooling.benchmark import variant_panel
from tooling.workbench import profile, storage


@dataclasses.dataclass(frozen=True)
class QualitySource:
    """Name one analysis sample and the externally prepared INFO table for it."""

    label: str
    sample_list: Path
    table: Path


@dataclasses.dataclass(frozen=True)
class QualitySummary:
    """Identify the inputs and number of eligible sites for a single sample set."""

    label: str
    sample_list_sha256: str
    table_sha256: str
    eligible_count: int


def proportion(text: str) -> float:
    """Use the same inclusive binary64 comparison as the per-site INFO diagnostic."""
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text):
        raise ValueError("Expected a decimal INFO value.")
    try:
        value = decimal.Decimal(text)
    except decimal.InvalidOperation as error:
        raise ValueError("Invalid decimal INFO.") from error
    if not 0 <= value <= 1 or (value != 0 and float(value) == 0):
        raise ValueError("INFO must be between zero and one.")
    return float(value)


def index_source(connection: sqlite3.Connection, bgen: Path, size: int) -> int:
    """Record every oriented source key once, in physical BGEN order."""
    connection.execute(
        "CREATE TABLE sites (ordinal INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL, "
        "observed INTEGER DEFAULT 0, eligible INTEGER DEFAULT 0)"
    )
    audit = variant_panel.ChromosomeAudit()
    with bgen.open("rb") as stream:
        header = profile.parse_header(stream, size)
        stream.seek(header.first_variant_offset)
        for _ in range(header.variant_count):
            record = variant_panel.read_key(stream, header, allow_padding=True)
            audit.observe(record)
            connection.execute("INSERT INTO sites (key) VALUES (?)", (record.key,))
            stream.seek(profile.read_genotype_extent(stream, header, 2).end_offset)
        if stream.tell() != header.file_size_bytes:
            raise ValueError("Unexpected trailing BGEN bytes.")
    return header.variant_count


def add_quality(
    connection: sqlite3.Connection, source: QualitySource, previous: int, expected: int, minimum: float
) -> QualitySummary:
    """Require exact coverage, including the sites rejected by earlier tables."""
    sample_digest = storage.file_digest(source.sample_list)
    with source.sample_list.open("rb") as sample_stream:
        if not any(chunk.strip() for chunk in iter(lambda: sample_stream.read(65536), b"")):
            raise ValueError("A sample list cannot be empty.")
    table_digest = storage.file_digest(source.table)
    observed = 0
    eligible = 0
    with source.table.open("rb") as stream:
        if variant_panel.key_line(stream).split("\t") != [*variant_panel.KEY_COLUMNS, "INFO"]:
            raise ValueError("Expected the five key columns followed by INFO.")
        while line := variant_panel.key_line(stream):
            *fields, information = line.split("\t")
            key = variant_panel.variant_key(fields, allow_padding=False)
            passes = proportion(information) >= minimum
            # Each previous table has already matched every row exactly once.
            # The guarded update rejects an unknown key or a repeat in the current table.
            change = connection.execute(
                "UPDATE sites SET observed = observed + 1, eligible = eligible + ? WHERE key = ? AND observed = ?",
                (int(passes), key, previous),
            )
            if change.rowcount != 1:
                raise ValueError("Unexpected or repeated key in quality table.")
            eligible += int(passes)
            observed += 1
    if observed != expected:
        raise ValueError("Incomplete quality table.")
    return QualitySummary(source.label, sample_digest.sha256, table_digest.sha256, eligible)


def write_selection(connection: sqlite3.Connection, count: int, output: Path) -> list[int]:
    """Write the intersection and count sites passing in zero through all sample sets."""
    chromosomes: list[str] = []
    histogram = [0] * (count + 1)
    with output.open("xb") as stream:
        stream.write(variant_panel.KEY_HEADER)
        for key, eligible in connection.execute("SELECT key, eligible FROM sites ORDER BY ordinal"):
            histogram[eligible] += 1
            if eligible == count:
                variant_panel.record_chromosome(chromosomes, key.partition("\t")[0])
                stream.write((key + "\n").encode())
    if not histogram[-1]:
        raise ValueError("No site passes in every sample set.")
    return histogram


def select_keys(bgen: Path, quality: list[QualitySource], minimum: float, output: Path) -> None:
    """Stage the selected keys and publish a receipt after checking input stability."""
    if os.path.lexists(output):
        raise ValueError("Use a new selection directory.")
    labels = {source.label for source in quality}
    if (
        not quality
        or len(labels) != len(quality)
        or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", label) for label in labels)
    ):
        raise ValueError("Expected distinct, valid analysis labels.")
    if not 0 <= minimum <= 1:
        raise ValueError("Invalid INFO cutoff.")
    paths = [bgen, *(source.sample_list for source in quality), *(source.table for source in quality)]
    identities = input_snapshot(paths)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        directory = Path(temporary)
        keys = directory / "selected.keys.tsv"
        source_digest = storage.file_digest(bgen)
        with contextlib.closing(sqlite3.connect(directory / "sites.db")) as connection:
            expected = index_source(connection, bgen, source_digest.size_bytes)
            summaries = [
                add_quality(connection, source, index, expected, minimum) for index, source in enumerate(quality)
            ]
            histogram = write_selection(connection, len(summaries), keys)
        receipt: dict[str, object] = {
            "schema_version": 1,
            "source_bgen_sha256": source_digest.sha256,
            "source_variant_count": expected,
            "min_info": minimum,
            "quality": [dataclasses.asdict(summary) for summary in summaries],
            "eligible_histogram": histogram,
            "selected_variant_count": histogram[-1],
            "selected_keys_sha256": storage.file_digest(keys).sha256,
        }
        publish(keys, receipt, identities, output)


def input_snapshot(paths: list[Path]) -> dict[Path, variant_panel.FileIdentity]:
    """Reject aliases and non-regular inputs before reading the source or sample sets."""
    if any(not path.is_file() for path in paths):
        raise ValueError("Expected regular selection inputs.")
    identities = {path: variant_panel.input_identity(path) for path in paths}
    if len({(identity.device, identity.inode) for identity in identities.values()}) != len(paths):
        raise ValueError("Use distinct selection inputs.")
    return identities


def publish(
    keys: Path, receipt: dict[str, object], identities: dict[Path, variant_panel.FileIdentity], output: Path
) -> None:
    """Check all input identities again and install the completion receipt last."""
    if any(variant_panel.input_identity(path) != before for path, before in identities.items()):
        raise ValueError("Inputs changed during selection.")
    manifest = keys.with_name("selection.json")
    manifest.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    output.mkdir(mode=0o700)
    for path in (keys, manifest):
        path.chmod(0o600)
        path.rename(output / path.name)


def main(arguments: list[str] | None = None) -> None:
    """Select only variants meeting one fixed INFO cutoff in every listed analysis sample."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--bgen", type=Path, action="append", required=True, help="Source REF-first Layout 2 BGEN")
    parser.add_argument("--min-info", action="append", required=True, help="Inclusive INFO cutoff from 0 through 1")
    parser.add_argument(
        "--quality",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL", "SAMPLE_LIST", "TABLE"),
        help="Repeat for each sample set. Each TSV must contain every BGEN key and its INFO.",
    )
    parser.add_argument("--out", type=Path, action="append", required=True, help="New private output directory")
    options, unknown = parser.parse_known_args(arguments)
    if unknown or any(len(values) != 1 for values in (options.bgen, options.min_info, options.out)):
        parser.error("Specify --bgen, --min-info and --out exactly once. Only --quality can be repeated.")
    try:
        quality = [QualitySource(label, Path(samples), Path(table)) for label, samples, table in options.quality]
        select_keys(options.bgen[0], quality, proportion(options.min_info[0]), options.out[0])
    except OSError, ValueError, sqlite3.Error, OverflowError:
        parser.error("Cannot select sites. Check inputs, complete unique keys, INFO values and a new output directory.")


if __name__ == "__main__":
    main()
