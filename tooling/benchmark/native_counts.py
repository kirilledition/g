"""Read native quantitative sample counts in physical variant order."""

from __future__ import annotations

import dataclasses
import itertools
import typing

from tooling.benchmark import variant_panel
from tooling.common import g_regenie
from tooling.workbench import manifest, outputs, preflight

if typing.TYPE_CHECKING:
    import collections.abc
    from pathlib import Path

    from tooling.workbench import storage, trait_samples


@dataclasses.dataclass(frozen=True)
class NativeRow:
    """Literal REF-first key and observed sample count from one native association."""

    key: str
    count: int


def validate_plan(
    plan: dict[str, object],
    selection: trait_samples.TraitSamples,
    columns: tuple[str, ...],
    inputs: dict[str, storage.FileDigest],
) -> str:
    """Bind a native phenotype to its ordered sample mask and relocatable inputs."""
    trait = plan.get("phenotype_name")
    if not isinstance(trait, str) or trait not in selection.indices:
        raise ValueError("Unexpected native phenotype.")
    mode = plan.get("multi_phenotype_sample_mode")
    if mode != g_regenie.RegenieMultiPhenotypeSampleMode.PER_PHENOTYPE and (
        len(selection.indices) != 1 or mode != g_regenie.RegenieMultiPhenotypeSampleMode.COMPLETE_CASE
    ):
        raise ValueError("Unexpected native sample selection mode.")
    indices = selection.indices[trait]
    fingerprint = preflight.fingerprint_sample_set(selection.samples, indices)
    if plan.get("sample_count") != len(indices) or plan.get("sample_set_fingerprint") != fingerprint:
        raise ValueError("Native sample count or ordered sample fingerprint differs from the selected mask.")
    if plan.get("covariate_names") != ["intercept", *columns]:
        raise ValueError("Native covariate names differ from the requested columns.")
    if not columns and plan.get("covariate_file") is not None:
        raise ValueError("Unexpected native covariate file.")
    for name, identity in inputs.items():
        if name == "bgen":
            # Native BGEN identity is path and inode based. Only size survives relocation.
            bgen = outputs.require_json_object(plan.get(name), name)
            if (
                bgen.get("content_hash_algorithm") != "opened-file-identity"
                or outputs.require_integer(bgen.get("size"), "BGEN size") != identity.size_bytes
            ):
                raise ValueError("Unexpected BGEN identity scheme or file size.")
        else:
            outputs.validate_content_identity(plan.get(name), identity, name)
    return trait


def validate_native(
    root: Path,
    selection: trait_samples.TraitSamples,
    variant_count: int,
    *,
    columns: tuple[str, ...],
    inputs: dict[str, storage.FileDigest],
) -> dict[str, tuple[Path, ...]]:
    """Verify a complete native QT run and order its parts by their first committed variant.

    The caller verifies the source BGEN digest, checks the ordered keys and counts
    and guards the complete file set against changes during the comparison.
    """
    required = {"bgen", "sample", "phenotype_file"}
    if columns:
        required.add("covariate_file")
    if inputs.keys() != required:
        raise ValueError("Expected exactly the input identities for the selected columns.")
    traits = tuple(selection.indices)
    analysis = manifest.Analysis(manifest.TraitType.QUANTITATIVE, traits, columns, None, None)
    # N and the variant keys are unchanged across the two QT statistic schemas.
    identities = outputs.validate_completed_outputs(
        root, traits, variant_count, analysis=analysis, allow_legacy_quantitative=True
    )
    parts: dict[str, tuple[Path, ...]] = {}
    for identity in identities:
        path = root / identity.relative_path
        if path.name != "run_manifest.json":
            continue
        snapshot = outputs.read_output_manifest(path)
        if snapshot.sha256 != identity.sha256:
            raise ValueError("Native manifest changed after Parquet validation.")
        plan = outputs.require_json_object(snapshot.contents["execution_plan"], "execution_plan")
        trait = validate_plan(plan, selection, columns, inputs)
        # Workbench checks full coverage without gaps or overlaps. Additionally
        # forbid A, B, A since no traversal of whole files can recover that order.
        commits = outputs.read_chunk_commits(snapshot.contents["committed_chunks"], "native output")
        names = [name for name, _ in itertools.groupby(commits, key=lambda commit: commit.chunk_file_name)]
        if len(set(names)) != len(names):
            raise ValueError("Native Parquet parts must each cover one contiguous interval.")
        parts[trait] = tuple(path.parent / "parts" / name for name in names)
    return parts


def iter_rows(parts: tuple[Path, ...]) -> collections.abc.Iterator[NativeRow]:
    """Stream the six required columns from validated parts, preserving literal allele order."""
    import pyarrow as pa
    import pyarrow.parquet

    try:
        for path in parts:
            with pyarrow.parquet.ParquetFile(path, page_checksum_verification=True) as reader:
                for batch in reader.iter_batches(
                    columns=[*variant_panel.KEY_COLUMNS, "N"], batch_size=8192, use_threads=False
                ):
                    columns = (column.to_pylist() for column in batch.columns)
                    for chromosome, position, identifier, first, second, count in zip(*columns, strict=True):
                        key = variant_panel.variant_key(
                            [chromosome, str(position), identifier, first, second], allow_padding=False
                        )
                        yield NativeRow(key, count)
    except (OSError, pa.ArrowException) as error:
        raise ValueError("Cannot decode native count rows.") from error
