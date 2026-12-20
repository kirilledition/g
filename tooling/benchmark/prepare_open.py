"""Prepare the public three-chromosome REGENIE example for the Step 2 matrix."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

from tooling.benchmark import variant_panel
from tooling.data import all_of_us_inputs
from tooling.workbench import manifest, preflight, profile, storage

SOURCE = Path(__file__).resolve().parents[2] / "reference/regenie-patched/example"
SOURCE_DIGESTS = {
    "example_3chr.bgen": "f7860162ba0f29e23e74ebcbbaaaf0e2d8d2db8a836550f62d4ef94d1cfcc612",
    "example_3chr.sample": "feaf0f9102223dccab2a3b5015db0a0e840230582f212e76362bb55802c6e6c5",
    "example_3chr.bed": "04e77d32c4c499b2dd5cf8f7845553cb122df13abc874581fdbc037301a090b9",
    "example_3chr.bim": "c583f94b51855dde94c9b99a1a44673c564f3dbe5f7f51940a5e80c890138fe2",
    "example_3chr.fam": "ecce9445d618baf1469c83fcc828cad6212891ddf897f98d354c625696532a33",
    "phenotype.txt": "11cefda9d6dcaf5e4501a484e9943666b06f8d659853537ba1b55a6bc5e28028",
    "phenotype_bin.txt": "1f5878159e0d83290c01ed6d1da7f32dd244585111f1794e75d36ec41cdc3415",
    "covariates.txt": "0d588a0cb4e335f50ace51734128232d5c24e49416182dee446bfaceea2d9749",
}
CHROMOSOMES = ["1", "2", "3"]
COVARIATES = ["V1", "V2", "V3"]


@dataclasses.dataclass(frozen=True)
class Step1Outputs:
    """Prediction files from one single-phenotype REGENIE fit."""

    predictions: Path
    loco: Path

    def verify_prefix(self, prefix: Path) -> None:
        """Require both output files at the paths produced by the recorded --out."""
        for path, suffix in ((self.predictions, "_pred.list"), (self.loco, "_1.loco")):
            expected = prefix.parent.resolve() / f"{prefix.name}{suffix}"
            if path.is_symlink() or path.parent.resolve() / path.name != expected:
                raise ValueError(f"Step 1 --out requires {expected} as a direct output file.")

    def verify_distinct(self, other: Step1Outputs) -> None:
        """Reject shared output files even when their directory entries have different names."""
        if self.predictions.samefile(other.predictions) or self.loco.samefile(other.loco):
            raise ValueError("QT and BT require distinct Step 1 prediction lists and LOCO files.")


def verified_sample_order(samples: tuple[profile.SampleIdentifier, ...], family_file: Path) -> str:
    """Hash ordered Oxford pairs after comparing them with the independent FAM input."""
    family_samples = all_of_us_inputs.read_family_samples(family_file)
    if len(family_samples) != len(samples):
        raise ValueError("Oxford and FAM sample counts differ.")
    digest = hashlib.sha256()
    for sample, family_sample in zip(samples, family_samples, strict=True):
        if sample.family != family_sample.family_id or sample.individual != family_sample.individual_id:
            raise ValueError("Oxford sample order differs from the FAM export.")
        digest.update(f"{sample.family}\t{sample.individual}\n".encode())
    return digest.hexdigest()


def write_selected_table(source: Path, destination: Path, columns: list[str], *, binary: bool = False) -> None:
    """Normalize upstream whitespace and convert the selected binary trait to 1/2."""
    with source.open() as records, destination.open("x") as output:
        header = next(records).split()
        indexes = [header.index(name) for name in ("FID", "IID", *columns)]
        output.write("\t".join(header[index] for index in indexes) + "\n")
        for record in records:
            fields = record.split()
            selected = [fields[index] for index in indexes]
            if binary:
                selected[-1] = {"0": "1", "1": "2"}[selected[-1]]
            output.write("\t".join(selected) + "\n")


def minimum_fixture_mac(path: Path) -> int:
    """Check all selected calls in this pinned, complete, unphased 8-bit fixture."""
    header = profile.read_header(path)
    minimum = 2 * header.sample_count
    with path.open("rb") as source:
        source.seek(header.first_variant_offset)
        for _ in range(header.variant_count):
            extent = profile.read_variant_extent(source, header)
            payload = profile.decompress_block(
                source.read(extent.payload_length), header.compression, extent.expanded_length
            )
            encoding = profile.inspect_probability_block(payload, header, extent.allele_count)
            if (
                extent.allele_count != 2
                or not encoding.all_samples_diploid
                or encoding.phased
                or encoding.probability_bits != 8
                or encoding.missing_sample_count
            ):
                raise ValueError("Unexpected encoding in the pinned complete-genotype fixture.")
            probabilities = payload[10 + header.sample_count :]
            allele_count_times_255 = 2 * sum(probabilities[::2]) + sum(probabilities[1::2])
            allele_count, remainder = divmod(allele_count_times_255, 255)
            if remainder:
                raise ValueError("Expected integer allele counts for the public hard-call fixture.")
            minimum = min(minimum, allele_count, 2 * header.sample_count - allele_count)
    return minimum


def verify_inputs(pinned: dict[Path, str]) -> None:
    """Stop if an input or earlier prediction changed during training."""
    for path, expected in pinned.items():
        if storage.file_digest(path).sha256 != expected:
            raise ValueError(f"Unexpected input content: {path.name}")


def prepare_panel(
    directory: Path, keys: Path, pinned: dict[Path, str], *, selection_sha256: str | None = None
) -> variant_panel.PanelReceipt:
    """Freeze a Step 2 subset while retaining the original three-chromosome Step 1 bed."""
    training = directory / "training"
    training.mkdir(mode=0o700)
    for suffix in ("bed", "bim", "fam"):
        source = SOURCE / f"example_3chr.{suffix}"
        destination = training / source.name
        shutil.copyfile(source, destination)
        pinned[destination] = pinned[source]
    requested = directory / "requested.keys.tsv"
    pinned[keys] = storage.file_digest(keys).sha256
    shutil.copyfile(keys, requested)
    pinned[requested] = pinned[keys]
    panel = directory / "panel"
    bgen = SOURCE / "example_3chr.bgen"
    sample = SOURCE / "example_3chr.sample"
    if selection_sha256 is not None:
        original = keys.with_name("selection.json")
        if storage.file_digest(original).sha256 != selection_sha256:
            raise ValueError("Selection receipt SHA-256 differs.")
        staged = requested.with_name(original.name)
        shutil.copyfile(original, staged)
        staged.chmod(0o600)
        for path in (original, staged, panel / original.name):
            pinned[path] = selection_sha256
    variant_panel.build_panel(bgen, sample, requested, panel, selection_sha256=selection_sha256)
    receipt = panel / "panel.json"
    pinned[receipt] = storage.file_digest(receipt).sha256
    selection = variant_panel.read_receipt(receipt)
    if (
        selection.source_bgen_sha256 != pinned[bgen]
        or selection.sample_sha256 != pinned[sample]
        or selection.keys_sha256 != pinned[keys]
        or selection.selection_sha256 != selection_sha256
    ):
        raise ValueError("The panel was built from unexpected inputs.")
    pinned[panel / "panel.bgen"] = selection.bgen_sha256
    pinned[panel / "panel.sample"] = selection.sample_sha256
    pinned[panel / "panel.keys.tsv"] = selection.ordered_keys_sha256
    verify_inputs(pinned)
    return selection


def prepare(
    directory: Path, regenie: str, *, variant_keys: Path | None = None, selection_sha256: str | None = None
) -> Path:
    """Verify pinned public example bytes and train two upstream LOCO models."""
    if selection_sha256 is not None and variant_keys is None:
        raise ValueError("--selection-sha256 requires --variant-keys.")
    executable = shutil.which(regenie)
    if executable is None:
        raise FileNotFoundError(f"Official REGENIE executable unavailable: {regenie}")
    executable = str(Path(executable).resolve())
    pinned = {SOURCE / name: digest for name, digest in SOURCE_DIGESTS.items()}
    verify_inputs(pinned)
    pinned[Path(executable)] = storage.file_digest(Path(executable)).sha256
    directory = directory.resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    training = SOURCE / "example_3chr"
    sample = SOURCE / "example_3chr.sample"
    bgen = SOURCE / "example_3chr.bgen"
    chromosomes = CHROMOSOMES
    if variant_keys is not None:
        # The selection receipt lives beside the requested key path, even when that path is a symlink.
        keys = variant_keys.absolute() if selection_sha256 is not None else variant_keys.resolve()
        selection = prepare_panel(directory, keys, pinned, selection_sha256=selection_sha256)
        training = directory / "training/example_3chr"
        sample = directory / "panel/panel.sample"
        bgen = directory / "panel/panel.bgen"
        chromosomes = list(selection.chromosomes)
    header = profile.read_header(bgen)
    family_file = training.with_suffix(".fam")
    ordered_samples = preflight.read_sample_identifiers(sample, header.sample_count)
    sample_order = verified_sample_order(ordered_samples, family_file)
    selected_samples = set(ordered_samples)
    minimum_mac = minimum_fixture_mac(bgen)
    if minimum_mac < 0.5:
        raise ValueError("The public example contains a variant below the Step 2 minMAC threshold.")
    covariates = directory / "covariates.tsv"
    write_selected_table(SOURCE / "covariates.txt", covariates, COVARIATES)
    pinned[covariates] = storage.file_digest(covariates).sha256
    data: dict[str, object] = {
        "dataset": "REGENIE public simulated 3-chromosome example",
        "bgen": str(bgen),
        "sample": str(sample),
        "covariates": covariates.name,
        "covariate_columns": COVARIATES,
        "chromosomes": chromosomes,
        "expected_variant_count": header.variant_count,
        "sample_count": header.sample_count,
        "minimum_observed_mac": minimum_mac,
        "source_sha256": SOURCE_DIGESTS,
        "step1_executable_sha256": pinned[Path(executable)],
        "bgen_sha256": pinned[bgen],
        "sample_sha256": pinned[sample],
        "sample_order_source": str(family_file),
        "sample_order_sha256": sample_order,
        "covariates_sha256": pinned[covariates],
    }
    if variant_keys is not None:
        data.update(
            variant_panel="panel/panel.json",
            variant_panel_sha256=pinned[directory / "panel/panel.json"],
            step1_source_files={
                f"example_3chr.{suffix}": f"training/example_3chr.{suffix}" for suffix in ("bed", "bim", "fam")
            },
        )
    covariate_values = preflight.read_selected_table(
        covariates, tuple(COVARIATES), binary=False, compare_with_regenie=True
    )
    history: list[dict[str, object]] = []
    receipt = directory / "step1-commands.json"
    previous_outputs: Step1Outputs | None = None
    for trait, name in (("qt", "phenotype.txt"), ("bt", "phenotype_bin.txt")):
        phenotype = directory / f"{trait}.tsv"
        write_selected_table(SOURCE / name, phenotype, ["Y1"], binary=trait == "bt")
        pinned[phenotype] = storage.file_digest(phenotype).sha256
        observations = preflight.read_selected_table(
            phenotype, ("Y1",), binary=trait == "bt", compare_with_regenie=True
        )
        if any(
            set(table) != selected_samples or any(None in row for row in table.values())
            for table in (covariate_values, observations)
        ):
            raise ValueError(
                "Computing minMAC over all BGEN samples requires identical complete phenotype and covariate masks."
            )
        if trait == "bt":
            case_count = sum(values == (2.0,) for values in observations.values())
            data["case_count"] = case_count
            data["control_count"] = header.sample_count - case_count
        prefix = directory / trait
        command = [
            executable,
            "--step",
            "1",
            "--bed",
            str(training),
            "--phenoFile",
            str(phenotype),
            "--phenoCol",
            "Y1",
            "--covarFile",
            str(covariates),
            "--covarColList",
            ",".join(COVARIATES),
            *(["--bt", "--cc12"] if trait == "bt" else ["--qt"]),
            "--bsize",
            "50",
            "--threads",
            "1",
            "--seed",
            "42",
            "--out",
            str(prefix),
        ]
        log_path = directory / f"{trait}-step1.stdout.log"
        entry: dict[str, object] = {"command": command, "log": log_path.name}
        history.append(entry)
        receipt.write_text(json.dumps(history, indent=2) + "\n")
        verify_inputs(pinned)
        start = time.monotonic()
        with log_path.open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        entry.update(return_code=result.returncode, wall_seconds=time.monotonic() - start)
        receipt.write_text(json.dumps(history, indent=2) + "\n")
        if result.returncode:
            raise RuntimeError(f"Upstream Step 1 exited {result.returncode}; see {log_path}.")
        verify_inputs(pinned)
        prediction_list = directory / f"{trait}_pred.list"
        loco = preflight.single_prediction_path(prediction_list, "Y1")
        outputs = Step1Outputs(prediction_list, loco)
        outputs.verify_prefix(prefix)
        if previous_outputs is not None:
            outputs.verify_distinct(previous_outputs)
        previous_outputs = outputs
        if not set(CHROMOSOMES).issubset(preflight.validate_loco(loco, selected_samples, compare_with_regenie=True)):
            raise ValueError(f"Missing chromosome in {trait} Step 1 predictions.")
        pinned[prediction_list] = storage.file_digest(prediction_list).sha256
        pinned[loco] = storage.file_digest(loco).sha256
        data.update(
            {
                f"{trait}_phenotypes": phenotype.name,
                f"{trait}_column": "Y1",
                f"{trait}_predictions": prediction_list.name,
                f"{trait}_phenotypes_sha256": pinned[phenotype],
                f"{trait}_predictions_sha256": pinned[prediction_list],
                f"{trait}_loco_sha256": pinned[loco],
            }
        )
        entry["trait"] = trait
        shared_inputs = {
            "source_sha256",
            "step1_executable_sha256",
            "bgen_sha256",
            "sample_sha256",
            "sample_order_source",
            "sample_order_sha256",
            "covariates_sha256",
            "covariate_columns",
            "sample_count",
            "chromosomes",
        }
        if variant_keys is not None:
            shared_inputs.update(
                ("variant_panel", "variant_panel_sha256", "expected_variant_count", "step1_source_files")
            )
        entry["inputs"] = {
            key: value for key, value in data.items() if key.startswith(f"{trait}_") or key in shared_inputs
        }
        receipt.write_text(json.dumps(history, indent=2) + "\n")
    verify_inputs(pinned)
    data["step1_receipt_sha256"] = storage.file_digest(receipt).sha256
    target = directory / "inputs.json"
    target.write_text(json.dumps(data, indent=2) + "\n")
    return target


def main(arguments: list[str] | None = None) -> None:
    """Prepare the input manifest from a clean checkout and an upstream binary."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--regenie", required=True, help="Path to the official REGENIE executable.")
    parser.add_argument("--out", type=Path, required=True, help="New local output directory.")
    parser.add_argument("--variant-keys", type=Path, help="Exact Step 2 keys TSV in variant_panel format.")
    parser.add_argument(
        "--selection-sha256",
        action="append",
        help="Pin the INFO selection.json next to --variant-keys and require exact BGEN order.",
    )
    options = parser.parse_args(arguments)
    selection_sha256 = None
    if options.selection_sha256 is not None:
        if options.variant_keys is None:
            parser.error("--selection-sha256 requires --variant-keys.")
        if len(options.selection_sha256) != 1:
            parser.error("Pass --selection-sha256 at most once.")
        selection_sha256 = options.selection_sha256[0]
        if not manifest.SHA256_PATTERN.fullmatch(selection_sha256):
            parser.error("Invalid selection SHA-256.")
    print(prepare(options.out, options.regenie, variant_keys=options.variant_keys, selection_sha256=selection_sha256))


if __name__ == "__main__":
    main()
