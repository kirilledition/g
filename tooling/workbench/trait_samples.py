"""Prepare private per-trait REGENIE keep files from approved, post-exclusion QT inputs."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
from pathlib import Path

from tooling.data import all_of_us_inputs
from tooling.workbench import manifest, preflight, profile


@dataclasses.dataclass(frozen=True)
class TraitSamples:
    """Physical Oxford order and the selected BGEN row indices for each trait."""

    samples: tuple[profile.SampleIdentifier, ...]
    indices: dict[str, tuple[int, ...]]

    def identifiers(self, trait: str) -> list[profile.SampleIdentifier]:
        """Resolve one mask in physical sample order."""
        return [self.samples[index] for index in self.indices[trait]]

    def summary(self) -> dict[str, object]:
        """Report mask equality and overlap without individual identifiers."""
        groups: dict[tuple[int, ...], list[str]] = {}
        masks = {name: set(indices) for name, indices in self.indices.items()}
        for name, indices in self.indices.items():
            groups.setdefault(indices, []).append(name)
        return {
            "source_sample_count": len(self.samples),
            "selected_sample_counts": {name: len(indices) for name, indices in self.indices.items()},
            "selected_sample_fingerprints": {
                name: preflight.fingerprint_sample_set(self.samples, indices) for name, indices in self.indices.items()
            },
            "groups": list(groups.values()),
            "common_sample_count": len(set.intersection(*masks.values())),
            "intersections": {
                name: {other: len(mask & other_mask) for other, other_mask in masks.items()}
                for name, mask in masks.items()
            },
        }


def select_samples(
    bgen: Path,
    sample: Path,
    phenotypes: Path,
    traits: tuple[str, ...],
    covariates: Path | None,
    columns: tuple[str, ...],
) -> TraitSamples:
    """Apply Workbench per-trait selection with the stricter REGENIE input conventions."""
    if bool(columns) != (covariates is not None):
        raise ValueError("Supply --covariates and --columns together.")
    preflight.validate_regenie_columns(traits, columns)
    with bgen.open("rb") as stream:
        header = profile.parse_header(stream, os.fstat(stream.fileno()).st_size)
        if header.layout != 2 or header.variant_count <= 0 or header.sample_count <= 0:
            raise ValueError("Expected a nonempty BGEN Layout 2 file.")
        samples = preflight.read_sample_identifiers(sample, header.sample_count)
        profile.validate_embedded_order(stream, header, samples)
    for identifier in samples:
        all_of_us_inputs.make_identity(identifier.family, identifier.individual)
    values = preflight.read_selected_table(phenotypes, traits, binary=False, compare_with_regenie=True)
    adjustments = (
        preflight.read_selected_table(covariates, columns, binary=False, compare_with_regenie=True)
        if covariates is not None
        else None
    )
    preflight.validate_regenie_identifiers(samples, values, adjustments)
    indices: dict[str, tuple[int, ...]] = {}
    for column, trait in enumerate(traits):
        indices[trait] = tuple(
            index
            for index, identifier in enumerate(samples)
            if identifier in values
            and values[identifier][column] is not None
            and (adjustments is None or (identifier in adjustments and None not in adjustments[identifier]))
        )
        if len(indices[trait]) <= len(columns) + 2:
            raise ValueError("Too few aligned nonmissing samples for a selected trait and covariate design.")
    return TraitSamples(samples, indices)


def check_sample_files(selection: TraitSamples, files: list[list[str]], *, with_header: bool = False) -> None:
    """Stream --write-samples rows in physical order, requiring an explicit --print-pheno choice."""
    paths = {trait: Path(path) for trait, path in files}
    if len(paths) != len(files) or paths.keys() != selection.indices.keys():
        raise ValueError("Supply exactly one --ids TRAIT PATH per selected trait.")
    seen: set[tuple[int, int]] = set()
    for trait, path in paths.items():
        with path.open(encoding="utf-8", newline="\n") as source:
            metadata = os.fstat(source.fileno())
            identity = (metadata.st_dev, metadata.st_ino)
            if identity in seen:
                raise ValueError("Each trait requires a separate REGENIE sample file.")
            seen.add(identity)
            rows = (line.removesuffix("\n").removesuffix("\r") for line in source)
            if with_header and next(rows, None) != f"{trait}\tNA":
                raise ValueError("Missing or invalid REGENIE phenotype header.")
            for index in selection.indices[trait]:
                identifier = selection.samples[index]
                if next(rows, None) != f"{identifier.family}\t{identifier.individual}":
                    raise ValueError("REGENIE sample identities or order differ from the selected mask.")
            if next(rows, None) is not None:
                raise ValueError("REGENIE reported extra sample rows.")


def check_predictions(selection: TraitSamples, path: Path) -> dict[str, list[str]]:
    """Require one absolute LOCO mapping and finite predictions for every selected sample."""
    predictions = preflight.read_prediction_list(path)
    if predictions.keys() != selection.indices.keys() or any(not item.is_absolute() for item in predictions.values()):
        raise ValueError("Supply one absolute LOCO path for each selected trait.")
    return {
        trait: list(preflight.validate_loco(prediction, selection.identifiers(trait), compare_with_regenie=True))
        for trait, prediction in predictions.items()
    }


def check_alignment(path: Path, summary: dict[str, object], chromosomes: dict[str, list[str]] | None) -> None:
    """Match the supplied Workbench alignment report to this selection."""
    try:
        alignment = manifest.mapping(
            json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=manifest.reject_duplicate_keys),
            "alignment",
        )
    except ValueError:
        raise ValueError("Invalid Workbench alignment JSON.") from None
    counts = alignment.get("selected_sample_counts")
    if (
        type(alignment.get("source_sample_count")) is not int
        or not isinstance(counts, dict)
        or any(type(value) is not int for value in counts.values())
        or any(
            alignment.get(key) != summary[key]
            for key in ("source_sample_count", "selected_sample_counts", "selected_sample_fingerprints")
        )
    ):
        raise ValueError("Workbench sample counts or fingerprints differ from the selected masks.")
    if chromosomes is not None and alignment.get("prediction_chromosomes") != chromosomes:
        raise ValueError("Workbench prediction chromosomes differ from the supplied LOCO files.")


def write_selection(directory: Path, selection: TraitSamples, summary: dict[str, object]) -> None:
    """Create a private directory, with the summary written last after all keep files."""
    directory.mkdir(mode=0o700, exist_ok=False)
    for trait in selection.indices:
        with (directory / f"{trait}.keep").open("x", encoding="utf-8", newline="\n") as output:
            os.fchmod(output.fileno(), 0o600)
            for identifier in selection.identifiers(trait):
                output.write(f"{identifier.family}\t{identifier.individual}\n")
    with (directory / "summary.json").open("x", encoding="utf-8") as output:
        os.fchmod(output.fileno(), 0o600)
        json.dump(summary, output, indent=2)
        output.write("\n")


def main(arguments: list[str] | None = None) -> None:
    """Prepare or independently recheck masks in a fresh, private local directory."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--bgen", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--phenotypes", type=Path, required=True, help="Approved wide quantitative TSV.")
    parser.add_argument("--traits", nargs="+", required=True)
    parser.add_argument("--covariates", type=Path)
    parser.add_argument("--columns", nargs="+", help="Selected covariate names.")
    parser.add_argument("--predictions", type=Path, help="Check one prediction list with absolute LOCO paths.")
    parser.add_argument(
        "--require-chromosome", action="append", help="Require this chromosome in every LOCO file. Repeat as needed."
    )
    parser.add_argument("--alignment", type=Path, help="Compare with Workbench alignment.json.")
    parser.add_argument("--ids", nargs=2, action="append", metavar=("TRAIT", "PATH"), help="Repeat per .regenie.ids.")
    parser.add_argument("--ids-with-header", action="store_true", help="Require --print-pheno in every IDs file.")
    parser.add_argument("--out", type=Path, required=True, help="New directory for private keep files and summary.")
    options = parser.parse_args(arguments)
    if options.ids_with_header and not options.ids:
        parser.error("--ids-with-header requires --ids.")
    if options.require_chromosome and not options.predictions:
        parser.error("--require-chromosome requires --predictions.")
    try:
        selection = select_samples(
            options.bgen,
            options.sample,
            options.phenotypes,
            manifest.names(options.traits, "traits", allow_empty=False),
            options.covariates,
            manifest.names(options.columns or [], "columns", allow_empty=True),
        )
        summary = selection.summary()
        chromosomes = check_predictions(selection, options.predictions) if options.predictions else None
        if chromosomes is not None and options.require_chromosome:
            required = {preflight.normalize_chromosome(value) for value in options.require_chromosome}
            if any(not required.issubset(observed) for observed in chromosomes.values()):
                raise ValueError("A required chromosome is missing from a LOCO file.")
            summary["required_chromosomes"] = sorted(required)
        if options.alignment:
            check_alignment(options.alignment, summary, chromosomes)
        if options.ids:
            check_sample_files(selection, options.ids, with_header=options.ids_with_header)
        summary["checked"] = {
            "predictions": chromosomes is not None,
            "alignment": options.alignment is not None,
            "ids": options.ids is not None,
        }
        write_selection(options.out, selection, summary)
    except FileExistsError:
        parser.error("Output already exists. Use a new private directory.")
    except OSError, UnicodeError, csv.Error:
        parser.error("Cannot read the local inputs or create the private output.")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
