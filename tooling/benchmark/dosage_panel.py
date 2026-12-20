"""Freeze a shared dosage INFO panel directly from BGEN and ordered sample lists."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import os
import re
import sqlite3
import struct
import subprocess
import tempfile
import typing
from pathlib import Path

from tooling.benchmark import info_panel, variant_panel
from tooling.data import all_of_us_inputs
from tooling.workbench import preflight, profile, storage


@dataclasses.dataclass(frozen=True)
class Request:
    """Describe the physical source, trusted decoder and one keep file per distinct sample set."""

    bgen: Path
    sample: Path
    decoder: Path
    masks: dict[str, Path]
    minimum: float
    output: Path


@dataclasses.dataclass(frozen=True)
class DosageSummary(info_panel.QualitySummary):
    """Bind native dosage statistics to a particular ordered subset of the SAMPLE file."""

    sample_count: int
    sample_set_fingerprint: str
    undefined_count: int


def sample_indices(path: Path, positions: dict[profile.SampleIdentifier, int]) -> list[int]:
    """Require unique, nonempty FID/IID pairs in increasing physical BGEN order."""
    indices: list[int] = []
    with path.open("rb") as stream:
        while line := variant_panel.key_line(stream):
            family, individual = line.split("\t")
            index = positions.get(profile.SampleIdentifier(family, individual))
            if index is None or (indices and index <= indices[-1]):
                raise ValueError("Unrecognized or unordered sample list.")
            indices.append(index)
    if not indices:
        raise ValueError("Empty sample list.")
    return indices


def read_information(value: str, count: int) -> float | None:
    """Accept only a promoted Float32 value or the native undefined marker."""
    if value == "NA":
        return None
    information = info_panel.proportion(value)
    if not count or struct.unpack("<f", struct.pack("<f", information))[0] != information:
        raise ValueError("Inconsistent native dosage INFO.")
    return information


@dataclasses.dataclass(frozen=True)
class Scan:
    """Identifiers of a complete physical-order scan and counts before intersection."""

    table_sha256: str
    eligible: int
    undefined: int


def collect(
    stream: typing.IO[bytes],
    connection: sqlite3.Connection,
    expected: int,
    selected: int,
    minimum: float,
) -> Scan:
    """Check the exact physical sequence and count passing sets on disk."""
    digest = hashlib.sha256()
    eligible = 0
    undefined = 0
    for ordinal in range(expected):
        line = stream.readline(128)
        if not line.endswith(b"\n"):
            raise ValueError("Missing or truncated dosage INFO row.")
        position, observations, value = line[:-1].decode("ascii").split("\t")
        if position != str(ordinal) or not observations.isdecimal():
            raise ValueError("Invalid ordinal or sample count.")
        count = int(observations)
        if str(count) != observations or count > selected:
            raise ValueError("Invalid observed sample count.")
        information = read_information(value, count)
        normalized = "NA" if information is None else format(information, ".17g")
        digest.update(f"{ordinal}\t{count}\t{normalized}\n".encode())
        if information is None:
            undefined += 1
        elif information >= minimum:
            # The ordered SQLite index starts at one. The decoder starts at zero.
            connection.execute("UPDATE sites SET eligible = eligible + 1 WHERE ordinal = ?", (ordinal + 1,))
            eligible += 1
    if stream.read(1):
        raise ValueError("Extra dosage INFO rows.")
    return Scan(digest.hexdigest(), eligible, undefined)


def scan_mask(
    request: Request, indices: list[int], connection: sqlite3.Connection, expected: int, directory: Path
) -> Scan:
    """Run the native reader without a validation cache, keeping sample indices off the command line."""
    environment = {name: value for name, value in os.environ.items() if name not in {"HOME", "XDG_CACHE_HOME"}}
    with tempfile.TemporaryFile(dir=directory) as selection:
        selection.writelines(f"{index}\n".encode() for index in indices)
        selection.seek(0)
        with subprocess.Popen(
            [request.decoder.resolve(strict=True), request.bgen],
            stdin=selection,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=environment,
        ) as process:
            if process.stdout is None:
                raise RuntimeError("Missing decoder output stream.")
            try:
                scan = collect(process.stdout, connection, expected, len(indices), request.minimum)
            except BaseException:
                process.kill()
                raise
            if process.wait():
                raise ValueError("Native BGEN validation or decoding failed.")
    return scan


def scan_samples(
    request: Request, connection: sqlite3.Connection, header: profile.BgenHeader, directory: Path
) -> list[DosageSummary]:
    """Use a single Oxford order for all masks and reject repeated memberships."""
    samples = preflight.read_sample_identifiers(request.sample, header.sample_count)
    for identifier in samples:
        all_of_us_inputs.make_identity(identifier.family, identifier.individual)
    with request.bgen.open("rb") as stream:
        profile.validate_embedded_order(stream, header, samples)
    positions = {identifier: index for index, identifier in enumerate(samples)}
    seen: set[str] = set()
    summaries: list[DosageSummary] = []
    for label, path in request.masks.items():
        indices = sample_indices(path, positions)
        fingerprint = preflight.fingerprint_sample_set(samples, indices)
        if fingerprint in seen:
            raise ValueError("Supply each distinct sample mask once.")
        seen.add(fingerprint)
        scan = scan_mask(request, indices, connection, header.variant_count, directory)
        summaries.append(
            DosageSummary(
                label=label,
                sample_list_sha256=storage.file_digest(path).sha256,
                table_sha256=scan.table_sha256,
                eligible_count=scan.eligible,
                sample_count=len(indices),
                sample_set_fingerprint=fingerprint,
                undefined_count=scan.undefined,
            )
        )
    return summaries


def select_keys(request: Request) -> None:
    """Publish a pinned intersection only after all native scans and input checks succeed."""
    if os.path.lexists(request.output):
        raise ValueError("Use a new selection directory.")
    if not request.masks or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", label) for label in request.masks):
        raise ValueError("Invalid sample set labels.")
    if not 0 <= request.minimum <= 1:
        raise ValueError("Invalid INFO cutoff.")
    paths = [request.bgen, request.sample, request.decoder, *request.masks.values()]
    identities = info_panel.input_snapshot(paths)
    source = storage.file_digest(request.bgen)
    sample = storage.file_digest(request.sample)
    decoder = storage.file_digest(request.decoder)
    with request.bgen.open("rb") as stream:
        header = profile.parse_header(stream, source.size_bytes)
    with tempfile.TemporaryDirectory(dir=request.output.parent) as temporary:
        directory = Path(temporary)
        keys = directory / "selected.keys.tsv"
        with contextlib.closing(sqlite3.connect(directory / "sites.db")) as connection:
            expected = info_panel.index_source(connection, request.bgen, source.size_bytes)
            if not expected or header.variant_count != expected:
                raise ValueError("Invalid BGEN record count.")
            summaries = scan_samples(request, connection, header, directory)
            histogram = info_panel.write_selection(connection, len(summaries), keys)
        receipt: dict[str, object] = {
            "schema_version": 2,
            "source_bgen_sha256": source.sha256,
            "source_variant_count": expected,
            "source_sample_sha256": sample.sha256,
            "source_sample_count": header.sample_count,
            "decoder_sha256": decoder.sha256,
            "metric": "g_dosage_variance_f32",
            "undefined_info": "exclude",
            "min_info": request.minimum,
            "quality": [dataclasses.asdict(summary) for summary in summaries],
            "eligible_histogram": histogram,
            "selected_variant_count": histogram[-1],
            "selected_keys_sha256": storage.file_digest(keys).sha256,
        }
        info_panel.publish(keys, receipt, identities, request.output)


def main(arguments: list[str] | None = None) -> None:
    """Prepare an INFO intersection without reading phenotypes or association results."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for option in ("--bgen", "--sample", "--decoder", "--out"):
        parser.add_argument(option, type=Path, action="append", required=True)
    parser.add_argument("--min-info", action="append", required=True, help="Inclusive threshold for defined INFO")
    parser.add_argument("--keep", nargs=2, action="append", required=True, metavar=("LABEL", "FILE"))
    options, unknown = parser.parse_known_args(arguments)
    if unknown or any(len(values) != 1 for name, values in vars(options).items() if name != "keep"):
        parser.error("Only --keep can be repeated.")
    masks = {name: Path(path) for name, path in options.keep}
    if len(masks) != len(options.keep):
        parser.error("Use a distinct label per sample mask.")
    try:
        select_keys(
            Request(
                options.bgen[0],
                options.sample[0],
                options.decoder[0],
                masks,
                info_panel.proportion(options.min_info[0]),
                options.out[0],
            )
        )
    except OSError, ValueError, sqlite3.Error, OverflowError:
        parser.error("Cannot select sites. Check the decoder, BGEN, SAMPLE, ordered keep lists and INFO cutoff.")


if __name__ == "__main__":
    main()
