"""Freeze an exact Step 2 site list while preserving Layout 2 genotype blocks."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import typing
from pathlib import Path

from tooling.benchmark import selection_receipt
from tooling.data import all_of_us_inputs
from tooling.workbench import manifest, preflight, profile, storage

KEY_COLUMNS = ["CHROM", "GENPOS", "ID", "ALLELE0", "ALLELE1"]
KEY_HEADER = ("\t".join(KEY_COLUMNS) + "\n").encode()
AUTOSOMES = frozenset(str(number) for number in range(1, 23))
PADDED_AUTOSOMES = {f"{number:02}": str(number) for number in range(1, 10)}
MAX_ALLELE_BYTES = 1 << 20
MAX_LINE_BYTES = 3 << 20


@dataclasses.dataclass(frozen=True)
class PanelReceipt:
    """Identities of the requested sites, source files and physical subset."""

    schema_version: int
    source_bgen_sha256: str
    keys_sha256: str
    sample_sha256: str
    bgen_sha256: str
    ordered_keys_sha256: str
    sample_count: int
    source_variant_count: int
    expected_variant_count: int
    chromosomes: tuple[str, ...]
    selection_sha256: str | None = dataclasses.field(default=None, kw_only=True)

    def verify_selection(self, path: Path) -> None:
        """Check the pinned INFO receipt against both the request and physical output order."""
        if self.selection_sha256 is None:
            return
        if self.keys_sha256 != self.ordered_keys_sha256:
            raise ValueError("INFO-selected keys must be in physical BGEN order.")
        selection_receipt.verify_selection(
            path,
            expected_sha256=self.selection_sha256,
            source_bgen_sha256=self.source_bgen_sha256,
            source_variant_count=self.source_variant_count,
            ordered_keys_sha256=self.ordered_keys_sha256,
            selected_variant_count=self.expected_variant_count,
            source_sample_sha256=self.sample_sha256,
            source_sample_count=self.sample_count,
        )


@dataclasses.dataclass(frozen=True)
class ChromosomeRewrite:
    """A one-to-one chromosome spelling change among selected physical records."""

    source: str
    target: str
    variant_count: int


@dataclasses.dataclass(frozen=True)
class CanonicalPanelReceipt(PanelReceipt):
    """Additional evidence for an explicit chromosome canonicalization request."""

    source_ordered_keys_sha256: str
    chromosome_rewrites: tuple[ChromosomeRewrite, ...]


def read_rewrites(value: manifest.JsonValue, receipt: PanelReceipt) -> tuple[ChromosomeRewrite, ...]:
    """Check a unique, ordered subset of the declared autosomal blocks."""
    if not isinstance(value, list) or len(value) > len(PADDED_AUTOSOMES):
        raise ValueError("Invalid chromosome rewrite list.")
    rewrites: list[ChromosomeRewrite] = []
    for item in value:
        fields = manifest.mapping(item, "chromosome rewrite")
        manifest.fields(fields, {"source", "target", "variant_count"}, set(), "chromosome rewrite")
        source = manifest.text(fields["source"], "source")
        target = manifest.text(fields["target"], "target")
        count = manifest.positive_integer(fields["variant_count"], "variant_count")
        if PADDED_AUTOSOMES.get(source) != target:
            raise ValueError("Invalid chromosome spelling change.")
        rewrites.append(ChromosomeRewrite(source, target, count))
    targets = [rewrite.target for rewrite in rewrites]
    if targets != [name for name in receipt.chromosomes if name in targets]:
        raise ValueError("Chromosome rewrites differ from the panel block order.")
    unchanged_blocks = len(receipt.chromosomes) - len(targets)
    unchanged_records = receipt.expected_variant_count - sum(rewrite.variant_count for rewrite in rewrites)
    if unchanged_records < unchanged_blocks or (not unchanged_blocks and unchanged_records):
        raise ValueError("Chromosome rewrite counts disagree with the selected panel size.")
    return tuple(rewrites)


def read_receipt(path: Path) -> PanelReceipt:
    """Validate the exact schema and any pinned INFO selection beside the receipt."""
    document = manifest.mapping(
        json.loads(path.read_bytes(), object_pairs_hook=manifest.reject_duplicate_keys), "panel"
    )
    version = manifest.positive_integer(document.get("schema_version"), "schema_version")
    if version not in (1, 2, 3):
        raise ValueError("Unsupported panel receipt version.")
    canonical = version == 2 or (version == 3 and "chromosome_rewrites" in document)
    schema = CanonicalPanelReceipt if canonical else PanelReceipt
    required = {field.name for field in dataclasses.fields(schema)}
    if version != 3:
        required.remove("selection_sha256")
    manifest.fields(document, required, set(), "panel")

    def digest(name: str) -> str:
        value = manifest.text(document[name], name)
        if not manifest.SHA256_PATTERN.fullmatch(value):
            raise ValueError("Invalid panel SHA-256.")
        return value

    source_count = manifest.positive_integer(document["source_variant_count"], "source_variant_count")
    expected = manifest.positive_integer(document["expected_variant_count"], "expected_variant_count")
    sample_count = manifest.positive_integer(document["sample_count"], "sample_count")
    if expected > source_count or max(source_count, sample_count) > 0xFFFFFFFF:
        raise ValueError("Invalid BGEN counts in panel receipt.")
    names = document["chromosomes"]
    if not isinstance(names, list) or not 1 <= len(names) <= expected:
        raise ValueError("Invalid chromosome list in panel receipt.")
    chromosomes = tuple(manifest.text(item, "chromosome") for item in names)
    if len(set(chromosomes)) != len(chromosomes) or not set(chromosomes) <= AUTOSOMES:
        raise ValueError("Expected unique autosomes in panel receipt.")
    receipt = PanelReceipt(
        version,
        digest("source_bgen_sha256"),
        digest("keys_sha256"),
        digest("sample_sha256"),
        digest("bgen_sha256"),
        digest("ordered_keys_sha256"),
        sample_count,
        source_count,
        expected,
        chromosomes,
        selection_sha256=digest("selection_sha256") if version == 3 else None,
    )
    receipt.verify_selection(path.with_name("selection.json"))
    if not canonical:
        return receipt
    return CanonicalPanelReceipt(
        **dataclasses.asdict(receipt),
        source_ordered_keys_sha256=digest("source_ordered_keys_sha256"),
        chromosome_rewrites=read_rewrites(document["chromosome_rewrites"], receipt),
    )


def variant_key(fields: list[str], *, allow_padding: bool) -> str:
    """Encode an unambiguous key in REF-first order, preserving allele and ID case."""
    if len(fields) != len(KEY_COLUMNS):
        raise ValueError("Expected exactly five key fields.")
    chromosome, position, identifier, reference, alternate = fields
    if allow_padding:
        chromosome = PADDED_AUTOSOMES.get(chromosome, chromosome)
    if chromosome not in AUTOSOMES:
        raise ValueError("Expected an autosomal chromosome.")
    if not (1 <= len(position) <= 10 and position.isascii() and position.isdecimal()) or (
        position != str(int(position)) or int(position) > 0xFFFFFFFF
    ):
        raise ValueError("Expected a canonical unsigned BGEN position.")
    if reference == alternate:
        raise ValueError("Expected two distinct alleles.")
    for token, limit in ((identifier, 65535), (reference, MAX_ALLELE_BYTES), (alternate, MAX_ALLELE_BYTES)):
        all_of_us_inputs.validate_token(token, "Variant key")
        if token in {".", "NA"} or not token.isprintable() or len(token.encode()) > limit:
            raise ValueError("Missing, invalid or oversized variant key field.")
    return "\t".join([chromosome, position, identifier, reference, alternate])


def key_line(stream: typing.BinaryIO) -> str:
    """Bound allocations and distinguish blank lines from EOF."""
    line = stream.readline(MAX_LINE_BYTES + 1)
    if len(line) > MAX_LINE_BYTES:
        raise ValueError("Variant table line exceeds the supported limit.")
    if not line:
        return ""
    content = line.decode().removesuffix("\n").removesuffix("\r")
    if not content:
        raise ValueError("Empty variant table line.")
    return content


class SiteIndex:
    """Track membership and enforce uniqueness across the complete source on disk."""

    def __init__(self, connection: sqlite3.Connection, requested: Path) -> None:
        """Load the requested set before reading any source sites."""
        self.connection = connection
        self.expected = 0
        self.matched = 0
        connection.execute("CREATE TABLE requested (key TEXT PRIMARY KEY) WITHOUT ROWID")
        connection.execute("CREATE TABLE seen (key TEXT PRIMARY KEY) WITHOUT ROWID")
        with requested.open("rb") as stream:
            if key_line(stream).split("\t") != KEY_COLUMNS:
                raise ValueError("Invalid variant key header.")
            while line := key_line(stream):
                key = variant_key(line.split("\t"), allow_padding=False)
                try:
                    connection.execute("INSERT INTO requested VALUES (?)", (key,))
                except sqlite3.IntegrityError as error:
                    raise ValueError("Duplicate requested variant.") from error
                self.expected += 1
        if not 1 <= self.expected <= 0xFFFFFFFF:
            raise ValueError("Invalid number of requested variants.")

    def select(self, key: str) -> bool:
        """Reject repeated full keys even outside the requested subset."""
        try:
            self.connection.execute("INSERT INTO seen VALUES (?)", (key,))
        except sqlite3.IntegrityError as error:
            raise ValueError("Duplicate source variant.") from error
        if self.connection.execute("SELECT 1 FROM requested WHERE key=?", (key,)).fetchone() is None:
            return False
        self.matched += 1
        return True

    def check_complete(self) -> None:
        """Require every requested key to occur exactly once."""
        if self.matched != self.expected:
            raise ValueError("Requested variants are missing.")


def verify_reference_keys(reference: Path, ordered_keys: Path, *, parity_scratch: Path | None = None) -> None:
    """Verify every upstream site against the frozen panel independently of row order."""
    with (
        tempfile.TemporaryDirectory(dir=reference.parent if parity_scratch is None else parity_scratch) as directory,
        contextlib.closing(sqlite3.connect(Path(directory) / "sites.db")) as connection,
        reference.open("rb") as stream,
    ):
        sites = SiteIndex(connection, ordered_keys)
        if key_line(stream).split()[:5] != KEY_COLUMNS:
            raise ValueError("Invalid reference table header.")
        while line := key_line(stream):
            if not sites.select(variant_key(line.split()[:5], allow_padding=True)):
                raise ValueError("Reference table contains an unexpected site.")
        sites.check_complete()


def read_token(stream: typing.BinaryIO, width: int) -> str:
    """Decode a bounded BGEN identifier or allele."""
    length = profile.read_unsigned(stream, width)
    if length > MAX_ALLELE_BYTES:
        raise ValueError("BGEN token exceeds the supported limit.")
    return profile.read_exact(stream, length).decode()


@dataclasses.dataclass(frozen=True)
class PhysicalKey:
    """Validated canonical key and position of the original chromosome token."""

    key: str
    label: str
    label_offset: int

    @property
    def chromosome(self) -> str:
        """Return the selected chromosome in the canonical key convention."""
        return PADDED_AUTOSOMES.get(self.label, self.label)


def read_key(stream: typing.BinaryIO, header: profile.BgenHeader, *, allow_padding: bool) -> PhysicalKey:
    """Use the second BGEN identifier (RSID) and both allele strings verbatim."""
    profile.skip_string(stream, 2, header.file_size_bytes)
    identifier = read_token(stream, 2)
    label_offset = stream.tell()
    chromosome = read_token(stream, 2)
    if not allow_padding and chromosome in PADDED_AUTOSOMES:
        raise ValueError("Literal matrix keys require unpadded BGEN chromosome labels. Resolve aliases before export.")
    position = profile.read_unsigned(stream, 4)
    if profile.read_unsigned(stream, 2) != 2:
        raise ValueError("Expected biallelic BGEN records.")
    reference = read_token(stream, 4)
    alternate = read_token(stream, 4)
    key = variant_key([chromosome, str(position), identifier, reference, alternate], allow_padding=allow_padding)
    return PhysicalKey(key, chromosome, label_offset)


def record_chromosome(chromosomes: list[str], chromosome: str) -> None:
    """Keep each retained chromosome in one contiguous LOCO block."""
    if chromosomes and chromosomes[-1] == chromosome:
        return
    if chromosome in chromosomes:
        raise ValueError("Panel contains disjoint blocks for the same chromosome.")
    chromosomes.append(chromosome)


class ChromosomeAudit:
    """Record original selected keys without storing a second site list."""

    def __init__(self, rewrites: tuple[ChromosomeRewrite, ...] = ()) -> None:
        """Start a fresh scan or recover the source spellings from a receipt."""
        self.labels = {rewrite.target: rewrite.source for rewrite in rewrites}
        self.counts: dict[str, int] = {}
        self.digest = hashlib.sha256(KEY_HEADER)

    def observe(self, record: PhysicalKey) -> None:
        """Ensure the source has only one spelling per canonical chromosome."""
        if self.labels.setdefault(record.chromosome, record.label) != record.label:
            raise ValueError("Mixed chromosome spellings in source BGEN.")

    def record_selected(self, record: PhysicalKey) -> None:
        """Reconstruct the literal source key, including any leading zero."""
        chromosome = record.chromosome
        if self.labels.get(chromosome, chromosome) != chromosome:
            self.digest.update(b"0")
            self.counts[chromosome] = self.counts.get(chromosome, 0) + 1
        self.digest.update((record.key + "\n").encode())

    def rewrites(self) -> tuple[ChromosomeRewrite, ...]:
        """List only changed records, grouped in physical chromosome order."""
        return tuple(ChromosomeRewrite(self.labels[name], name, count) for name, count in self.counts.items())


def verify_matrix_layout(bgen: Path, header: profile.BgenHeader, receipt: PanelReceipt | None) -> tuple[str, ...]:
    """Check physical records and return the chromosomes encountered in the BGEN."""
    digest = hashlib.sha256(KEY_HEADER)
    audit = ChromosomeAudit(receipt.chromosome_rewrites) if isinstance(receipt, CanonicalPanelReceipt) else None
    chromosomes: list[str] = []
    with bgen.open("rb") as stream:
        stream.seek(header.first_variant_offset)
        for _ in range(header.variant_count):
            if receipt is None:
                # Unfiltered fixtures need only the LOCO block order check.
                profile.skip_string(stream, 2, header.file_size_bytes)
                profile.skip_string(stream, 2, header.file_size_bytes)
                label = read_token(stream, 2)
                chromosome = PADDED_AUTOSOMES.get(label, label)
                if chromosome not in AUTOSOMES:
                    raise ValueError("Matrix BGEN must use autosome labels 1 through 22.")
                record_chromosome(chromosomes, chromosome)
                stream.seek(profile.read_variant_after_chromosome(stream, header).end_offset)
                continue
            record = read_key(stream, header, allow_padding=False)
            record_chromosome(chromosomes, record.chromosome)
            digest.update((record.key + "\n").encode())
            if audit is not None:
                audit.record_selected(record)
            stream.seek(profile.read_genotype_extent(stream, header, 2).end_offset)
        if stream.tell() != header.file_size_bytes:
            raise ValueError("Unexpected trailing panel bytes.")
    if receipt is not None and (
        tuple(chromosomes) != receipt.chromosomes or digest.hexdigest() != receipt.ordered_keys_sha256
    ):
        raise ValueError("Physical BGEN keys differ from the ordered panel receipt.")
    if (
        audit is not None
        and isinstance(receipt, CanonicalPanelReceipt)
        and (
            audit.rewrites() != receipt.chromosome_rewrites
            or audit.digest.hexdigest() != receipt.source_ordered_keys_sha256
        )
    ):
        raise ValueError("Physical BGEN keys differ from the declared source chromosome mapping.")
    return tuple(chromosomes)


def copy_bytes(source: typing.BinaryIO, target: typing.BinaryIO, length: int) -> None:
    """Copy a fixed byte range without buffering the complete range."""
    while length:
        block = profile.read_exact(source, min(length, 1024 * 1024))
        target.write(block)
        length -= len(block)


def copy_panel(
    source: typing.BinaryIO,
    directory: Path,
    header: profile.BgenHeader,
    sites: SiteIndex,
    audit: ChromosomeAudit | None,
) -> tuple[str, ...]:
    """Retain source order and copy all genotype blocks without decoding."""
    chromosomes: list[str] = []
    with (directory / "panel.bgen").open("xb") as target, (directory / "panel.keys.tsv").open("xb") as ordered:
        ordered.write(KEY_HEADER)
        source.seek(0)
        copy_bytes(source, target, 8)
        target.write(sites.expected.to_bytes(4, "little"))
        source.seek(12)
        copy_bytes(source, target, header.first_variant_offset - 12)
        for _ in range(header.variant_count):
            start = source.tell()
            record = read_key(source, header, allow_padding=True)
            extent = profile.read_genotype_extent(source, header, 2)
            if audit is not None:
                audit.observe(record)
            if not sites.select(record.key):
                source.seek(extent.end_offset)
                continue
            record_chromosome(chromosomes, record.chromosome)
            source.seek(start)
            if audit is not None:
                audit.record_selected(record)
                if record.label != record.chromosome:
                    copy_bytes(source, target, record.label_offset - start)
                    # Replace just the uint16 length and the original ASCII token.
                    source.seek(2 + len(record.label), os.SEEK_CUR)
                    label = record.chromosome.encode("ascii")
                    target.write(len(label).to_bytes(2, "little") + label)
            copy_bytes(source, target, extent.end_offset - source.tell())
            ordered.write((record.key + "\n").encode())
        if source.tell() != header.file_size_bytes:
            raise ValueError("Unexpected trailing BGEN bytes.")
        sites.check_complete()
    return tuple(chromosomes)


@dataclasses.dataclass(frozen=True)
class FileIdentity:
    """Filesystem fields that remain stable across reads."""

    device: int
    inode: int
    size: int
    modified: int
    changed: int


def input_identity(path: Path) -> FileIdentity:
    """Track file replacement and writes across parsing, hashing and copying."""
    status = path.stat()
    return FileIdentity(status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)


def check_sample_order(stream: typing.BinaryIO, header: profile.BgenHeader, sample: Path) -> None:
    """Require one consistent embedded identifier convention across all samples."""
    identifiers = preflight.read_sample_identifiers(sample, header.sample_count)
    if not identifiers:
        raise ValueError("Expected a nonempty sample.")
    profile.validate_embedded_order(stream, header, identifiers)


def prepare_panel(
    bgen: Path, sample: Path, keys: Path, directory: Path, *, canonicalize_chromosomes: bool = False
) -> PanelReceipt:
    """Check both input formats and bind all artifacts to the same input snapshot."""
    identities = {path: input_identity(path) for path in (bgen, sample, keys)}
    source_digest = storage.file_digest(bgen)
    keys_digest = storage.file_digest(keys)
    sample_digest = storage.file_digest(sample)
    sample_copy = directory / "panel.sample"
    shutil.copyfile(sample, sample_copy)
    if storage.file_digest(sample_copy) != sample_digest:
        raise ValueError("Oxford SAMPLE copy differs.")
    with contextlib.closing(sqlite3.connect(directory / "sites.db")) as connection, bgen.open("rb") as stream:
        header = profile.parse_header(stream, source_digest.size_bytes)
        check_sample_order(stream, header, sample_copy)
        sites = SiteIndex(connection, keys)
        audit = ChromosomeAudit() if canonicalize_chromosomes else None
        chromosomes = copy_panel(stream, directory, header, sites, audit)
    if any(input_identity(path) != before for path, before in identities.items()):
        raise ValueError("Inputs changed during panel preparation.")
    output = directory / "panel.bgen"
    output_header = profile.validate_record_boundaries(output)
    receipt = PanelReceipt(
        schema_version=2 if canonicalize_chromosomes else 1,
        source_bgen_sha256=source_digest.sha256,
        keys_sha256=keys_digest.sha256,
        sample_sha256=sample_digest.sha256,
        bgen_sha256=storage.file_digest(output).sha256,
        ordered_keys_sha256=storage.file_digest(directory / "panel.keys.tsv").sha256,
        sample_count=header.sample_count,
        source_variant_count=header.variant_count,
        expected_variant_count=sites.expected,
        chromosomes=chromosomes,
    )
    if audit is None:
        return receipt
    canonical = CanonicalPanelReceipt(
        **dataclasses.asdict(receipt),
        source_ordered_keys_sha256=audit.digest.hexdigest(),
        chromosome_rewrites=audit.rewrites(),
    )
    verify_matrix_layout(output, output_header, canonical)
    return canonical


def build_panel(
    bgen: Path,
    sample: Path,
    keys: Path,
    output: Path,
    *,
    canonicalize_chromosomes: bool = False,
    selection_sha256: str | None = None,
) -> None:
    """Stage private artifacts, reserving a fresh directory and publishing the receipt last."""
    if os.path.lexists(output):
        raise ValueError("Output already exists.")
    original = keys.with_name("selection.json")
    if selection_sha256 is not None and storage.file_digest(original).sha256 != selection_sha256:
        raise ValueError("Selection receipt SHA-256 differs.")
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        directory = Path(temporary)
        receipt = prepare_panel(bgen, sample, keys, directory, canonicalize_chromosomes=canonicalize_chromosomes)
        files = ["panel.bgen", "panel.sample", "panel.keys.tsv"]
        if selection_sha256 is not None:
            selection = directory / "selection.json"
            shutil.copyfile(original, selection)
            receipt = dataclasses.replace(receipt, schema_version=3, selection_sha256=selection_sha256)
            receipt.verify_selection(selection)
            files.append(selection.name)
        document = dataclasses.asdict(receipt)
        if selection_sha256 is None:
            del document["selection_sha256"]
        (directory / "panel.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
        output.mkdir(mode=0o700)
        for name in (*files, "panel.json"):
            path = directory / name
            path.chmod(0o600)
            path.rename(output / name)


def main(arguments: list[str] | None = None) -> None:
    """Select an exact list of biallelic autosomal sites without genotype conversion."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--bgen", type=Path, action="append", required=True, help="Source Layout 2 BGEN in REF-first order"
    )
    parser.add_argument("--sample", type=Path, action="append", required=True, help="Matching Oxford SAMPLE")
    parser.add_argument(
        "--keys", type=Path, action="append", required=True, help="Tab-separated CHROM GENPOS ID ALLELE0 ALLELE1"
    )
    parser.add_argument("--out", type=Path, action="append", required=True, help="New private panel directory")
    parser.add_argument(
        "--selection-sha256",
        action="append",
        help="Pin and copy the INFO selection.json next to --keys and require exact BGEN order.",
    )
    parser.add_argument(
        "--canonicalize-chromosomes",
        action="store_true",
        help="Rewrite selected BGEN chromosome labels 01 through 09 to 1 through 9 and record the mapping.",
    )
    options = parser.parse_args(arguments)
    if any(len(values) != 1 for values in (options.bgen, options.sample, options.keys, options.out)):
        parser.error("Specify --bgen, --sample, --keys and --out exactly once.")
    if options.selection_sha256 is not None and len(options.selection_sha256) != 1:
        parser.error("Pass --selection-sha256 at most once.")
    try:
        build_panel(
            options.bgen[0],
            options.sample[0],
            options.keys[0],
            options.out[0],
            canonicalize_chromosomes=options.canonicalize_chromosomes,
            selection_sha256=options.selection_sha256[0] if options.selection_sha256 else None,
        )
    except OSError, ValueError, sqlite3.Error, OverflowError:
        parser.error("Cannot freeze panel. Check BGEN, SAMPLE, unique complete site keys and a new output directory.")


if __name__ == "__main__":
    main()
