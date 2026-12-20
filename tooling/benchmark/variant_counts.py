"""Check per-variant QT sample counts against BGEN for g and single-trait REGENIE runs."""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

from tooling.benchmark import bgen_counts, native_counts, variant_panel
from tooling.workbench import manifest, outputs, storage, trait_samples

COUNT_HEADER = b"CHROM\tGENPOS\tID\tALLELE0\tALLELE1\tN\n"
REFERENCE_COLUMNS = [
    *variant_panel.KEY_COLUMNS,
    "A1FREQ",
    "INFO",
    "N",
    "TEST",
    "BETA",
    "SE",
    "CHISQ",
    "LOG10P",
    "EXTRA",
]


@dataclasses.dataclass(frozen=True)
class Request:
    """Named local files and the quantitative sample selection shared by both scans."""

    inputs: dict[str, Path]
    traits: tuple[str, ...]
    columns: tuple[str, ...]
    native: Path
    references: dict[str, Path]
    identifiers: dict[str, Path]
    bgen_sha256: str | None
    with_header: bool
    output: Path


def per_trait(entries: list[list[str]], traits: tuple[str, ...]) -> dict[str, Path]:
    """Require one assignment per trait without relying on argument order."""
    files = {trait: Path(path) for trait, path in entries}
    if len(files) != len(entries) or files.keys() != set(traits):
        raise ValueError("Incomplete or repeated trait assignment.")
    return files


def parse_request(options: argparse.Namespace) -> Request:
    """Reject repeated singleton flags and ambiguous table selections."""
    for name, values in vars(options).items():
        if name not in {"ids", "reference"} and values is not None and len(values) != 1:
            raise ValueError("Repeated option.")
    traits = manifest.names(options.traits[0], "traits", allow_empty=False)
    inputs = {"bgen": options.bgen[0], "sample": options.sample[0], "phenotype_file": options.phenotypes[0]}
    if options.covariates:
        inputs["covariate_file"] = options.covariates[0]
    references = per_trait(options.reference, traits)
    identifiers = per_trait(options.ids, traits)
    for trait, reference in references.items():
        if not reference.name.endswith(f"_{trait}.regenie") or identifiers[trait] != reference.with_suffix(
            ".regenie.ids"
        ):
            raise ValueError("Expected paired single-trait REGENIE tables and sample lists.")
    return Request(
        inputs,
        traits,
        manifest.names(options.columns[0] if options.columns else [], "columns", allow_empty=True),
        options.native[0],
        references,
        identifiers,
        options.bgen_sha256[0] if options.bgen_sha256 else None,
        bool(options.ids_with_header),
        options.out[0],
    )


def snapshot(request: Request) -> dict[Path, variant_panel.FileIdentity]:
    """Track changes and disallow aliases across all inputs and native files."""
    if (
        request.output.exists()
        or request.output.is_symlink()
        or request.output.resolve().is_relative_to(request.native.resolve())
    ):
        raise ValueError("Use a new output outside the native run.")
    paths = [
        *request.inputs.values(),
        *request.references.values(),
        *request.identifiers.values(),
        *outputs.collect_output_files(request.native),
    ]
    files: dict[Path, variant_panel.FileIdentity] = {}
    identities: set[tuple[int, int]] = set()
    for path in paths:
        if not path.is_file():
            raise ValueError("Expected a regular file.")
        identity = variant_panel.input_identity(path)
        identities.add((identity.device, identity.inode))
        files[path] = identity
    if len(identities) != len(paths):
        raise ValueError("Use distinct input files.")
    return files


class CountStream:
    """Bind a count to each oriented site and its position in the scan."""

    def __init__(self, eligible: int) -> None:
        """Start a new stream for one trait."""
        self.eligible = eligible
        self.digest = hashlib.sha256(COUNT_HEADER)
        self.variants = self.incomplete_variants = self.missing_calls = self.maximum = 0
        self.minimum = eligible

    def observe(self, key: str, count: int) -> None:
        """Include the full key and the literal integer denominator in the digest."""
        if not 0 <= count <= self.eligible:
            raise ValueError("Invalid sample count.")
        self.digest.update(f"{key}\t{count}\n".encode())
        self.variants += 1
        self.incomplete_variants += int(count < self.eligible)
        self.missing_calls += self.eligible - count
        self.minimum = min(count, self.minimum)
        self.maximum = max(count, self.maximum)

    def verify(self, observed: CountStream) -> None:
        """Check the complete ordered stream including the final row."""
        if not self.variants or self.variants != observed.variants or self.digest.digest() != observed.digest.digest():
            raise ValueError("Different ordered sites or sample counts.")

    def summary(self) -> dict[str, int | str]:
        """Report only aggregates and an ordered SHA-256."""
        return {
            "variants": self.variants,
            "min_n": self.minimum,
            "max_n": self.maximum,
            "incomplete_variants": self.incomplete_variants,
            "missing_calls": self.missing_calls,
            "ordered_keys_n_sha256": self.digest.hexdigest(),
        }


def expected_counts(request: Request, selection: trait_samples.TraitSamples) -> dict[str, CountStream]:
    """Count every missing genotype once per selected mask and require unique source keys."""
    streams = {trait: CountStream(len(indices)) for trait, indices in selection.indices.items()}
    with (
        tempfile.TemporaryDirectory(dir=request.output.parent) as directory,
        contextlib.closing(sqlite3.connect(Path(directory) / "seen.sqlite")) as connection,
    ):
        connection.execute("CREATE TABLE seen (key TEXT PRIMARY KEY) WITHOUT ROWID")
        for row in bgen_counts.iter_counts(request.inputs["bgen"], selection):
            connection.execute("INSERT INTO seen VALUES (?)", (row.key,))
            for trait, stream in streams.items():
                stream.observe(row.key, row.counts[trait])
    return streams


def verify_reference(path: Path, expected: CountStream) -> None:
    """Read the single-trait additive BGEN export and reject noncanonical counts."""
    observed = CountStream(expected.eligible)
    with path.open("rb") as source:
        if variant_panel.key_line(source).split() != REFERENCE_COLUMNS:
            raise ValueError("Expected the standard single-trait BGEN header.")
        while line := variant_panel.key_line(source):
            fields = line.split()
            if len(fields) != len(REFERENCE_COLUMNS) or fields[8] != "ADD":
                raise ValueError("Expected a single additive test per variant.")
            count = fields[7]
            if not 1 <= len(count) <= 10 or not count.isascii() or not count.isdecimal() or str(int(count)) != count:
                raise ValueError("Expected a canonical decimal N.")
            observed.observe(variant_panel.variant_key(fields[:5], allow_padding=False), int(count))
    expected.verify(observed)


def check_counts(request: Request) -> None:
    """Verify masks, count streams and stable input identities before writing a receipt."""
    before = snapshot(request)
    inputs = {name: storage.file_digest(path) for name, path in request.inputs.items()}
    if request.bgen_sha256 is not None and request.bgen_sha256 != inputs["bgen"].sha256:
        raise ValueError("BGEN SHA-256 differs from the expected value.")
    selection = trait_samples.select_samples(
        request.inputs["bgen"],
        request.inputs["sample"],
        request.inputs["phenotype_file"],
        request.traits,
        request.inputs.get("covariate_file"),
        request.columns,
    )
    trait_samples.check_sample_files(
        selection, [[name, str(path)] for name, path in request.identifiers.items()], with_header=request.with_header
    )
    expected = expected_counts(request, selection)
    parts = native_counts.validate_native(
        request.native, selection, expected[request.traits[0]].variants, columns=request.columns, inputs=inputs
    )
    for trait, stream in expected.items():
        observed = CountStream(stream.eligible)
        for row in native_counts.iter_rows(parts[trait]):
            observed.observe(row.key, row.count)
        stream.verify(observed)
        verify_reference(request.references[trait], stream)
    report = {
        "schema_version": 1,
        "scope": "ordered_variant_counts",
        "status": "passed",
        "bgen_sha256_pinned": request.bgen_sha256 is not None,
        "native_bgen_content_verified": False,
        "reference_run_provenance_verified": False,
        "sha256": {
            "inputs": {name: digest.sha256 for name, digest in inputs.items()},
            "native_manifests": sorted(
                storage.file_digest(path).sha256
                for path in before
                if path.name == "run_manifest.json" and path.is_relative_to(request.native)
            ),
            "references": {name: storage.file_digest(path).sha256 for name, path in request.references.items()},
            "ids": {name: storage.file_digest(path).sha256 for name, path in request.identifiers.items()},
        },
        "selection": selection.summary(),
        "columns": request.columns,
        "ids_with_header": request.with_header,
        "counts": {name: stream.summary() for name, stream in expected.items()},
    }
    if snapshot(request) != before:
        raise ValueError("Files changed during verification.")
    with tempfile.TemporaryDirectory(dir=request.output.parent) as directory:
        receipt = Path(directory) / "summary.json"
        receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        receipt.chmod(0o600)
        request.output.mkdir(mode=0o700)
        receipt.rename(request.output / receipt.name)


def main(arguments: list[str] | None = None) -> None:
    """Audit a physical Step 2 panel in a private directory."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("bgen", "sample", "phenotypes", "covariates", "native", "out"):
        parser.add_argument(f"--{name}", type=Path, action="append", required=name != "covariates")
    parser.add_argument("--bgen-sha256", action="append", help="Require the input digest in the original job.")
    parser.add_argument("--traits", nargs="+", action="append", required=True)
    parser.add_argument("--columns", nargs="+", action="append")
    for name in ("reference", "ids"):
        parser.add_argument(f"--{name}", nargs=2, action="append", required=True, metavar=("TRAIT", "PATH"))
    parser.add_argument("--ids-with-header", action="append_const", const=True, help="Require --print-pheno headers.")
    options = parser.parse_args(arguments)
    try:
        check_counts(parse_request(options))
    except OSError, ValueError, RuntimeError, csv.Error, OverflowError, sqlite3.Error:
        parser.error(
            "Count audit failed. Check inputs, sample masks, native files, ordered keys, N and output location."
        )


if __name__ == "__main__":
    main()
