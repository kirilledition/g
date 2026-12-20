"""The denominator audit must bind ordered trait masks and physical native rows."""

from __future__ import annotations

import hashlib
import json
import typing

import pyarrow as pa
import pyarrow.parquet
import pytest

from tooling.benchmark import native_counts
from tooling.workbench import association_rows, preflight, profile, storage, trait_samples

if typing.TYPE_CHECKING:
    from pathlib import Path

SAMPLES = tuple(profile.SampleIdentifier("family", str(index)) for index in range(6))
FIRST = trait_samples.TraitSamples(SAMPLES, {"first": (0, 1, 2, 3, 4)})
BOTH = trait_samples.TraitSamples(SAMPLES, {**FIRST.indices, "second": (1, 2, 3, 4, 5)})
INPUTS = {
    "bgen": storage.FileDigest("0" * 64, 237),
    "sample": storage.FileDigest("1" * 64, 39),
    "phenotype_file": storage.FileDigest("2" * 64, 88),
}
ADJUSTED = {**INPUTS, "covariate_file": storage.FileDigest("3" * 64, 63)}
COLUMNS = ("age", "height")
PARTS = ("z.parquet", "z.parquet", "a.parquet")


def write_output(
    root: Path,
    trait: str = "first",
    *,
    columns: tuple[str, ...] = (),
    changes: dict[str, object] | None = None,
    legacy: bool = False,
    files: tuple[str, ...] = PARTS,
    counts: tuple[int, ...] = (5, 4, 3),
    ranges: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3)),
) -> None:
    """Recompute plan, footer and content hashes even for a semantically invalid output."""
    directory = root / f"{trait}.run"
    (directory / "parts").mkdir(parents=True)
    writer: dict[str, object] = {"parquet_part_binding": "execution_plan_hash_sha256_v2"}
    if legacy:
        writer["result_statistic_dtype"] = "float32"
    else:
        writer["result_statistic_dtypes"] = {
            "BETA": "float32",
            "SE": "float32",
            "CHISQ": "float64",
            "LOG10P": "float64",
        }
    plan: dict[str, object] = {
        "phenotype_name": trait,
        "variant_count": 3,
        "sample_count": 5,
        "sample_set_fingerprint": preflight.fingerprint_sample_set(SAMPLES, BOTH.indices[trait]),
        "multi_phenotype_sample_mode": "per-phenotype",
        "association_mode": "regenie2_linear",
        "binary_correction_plan": {"method": "score_only"},
        "output_writer": writer,
        "covariate_names": ["intercept", *columns],
        "bgen": {
            "path": "/old/source.bgen",
            "size": INPUTS["bgen"].size_bytes,
            "content_hash_algorithm": "opened-file-identity",
        },
    }
    for name, digest in (ADJUSTED if columns else INPUTS).items():
        if name != "bgen":
            plan[name] = {
                "path": "/old/" + name,
                "content_hash_algorithm": "sha256",
                "content_sha256": digest.sha256,
                "size": digest.size_bytes,
            }
    plan.update(changes or {})
    plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    commits = [
        {
            "chunk_identifier": start,
            "variant_start_index": start,
            "variant_stop_index": stop,
            "row_count": stop - start,
            "chunk_file_name": name,
        }
        for name, (start, stop) in zip(files, ranges, strict=True)
    ]
    hashes = {}
    for name in dict.fromkeys(files):
        part_commits = [commit for commit in commits if commit["chunk_file_name"] == name]
        positions = [
            position
            for part, (start, stop) in zip(files, ranges, strict=True)
            if part == name
            for position in range(start, stop)
        ]
        size = len(positions)
        fields = {
            "CHROM": ["22"] * size,
            "GENPOS": positions,
            "ID": ["site"] * size,
            "ALLELE0": ["D"] * size,
            "ALLELE1": ["d"] * size,
            "A1FREQ": [0.5] * size,
            "INFO": [1.0] * size,
            "N": [counts[position] for position in positions],
            "BETA": [0.0] * size,
            "SE": [1.0] * size,
            "CHISQ": [0.0] * size,
            "LOG10P": [0.0] * size,
            "CORRECTION_METHOD": ["score"] * size,
            "CORRECTION_STATUS": ["success"] * size,
        }
        metadata = {
            b"g.output.chunk_commits": json.dumps(part_commits).encode(),
            b"g.output.execution_plan_hash": plan_hash.encode(),
        }
        schema = association_rows.BINARY_SCHEMA if legacy else association_rows.QUANTITATIVE_SCHEMA
        table = pa.table(fields, schema=schema).replace_schema_metadata(metadata)
        path = directory / "parts" / name
        pyarrow.parquet.write_table(table, path, row_group_size=1, write_page_checksum=True)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "status": "completed",
        "execution_plan": plan,
        "execution_plan_hash": plan_hash,
        "committed_chunks": list(reversed(commits)),
        "part_sha256": hashes,
    }
    (directory / "run_manifest.json").write_text(json.dumps(manifest))


def test_relocated_root_orders_parts_by_commit_and_preserves_counts_and_case(tmp_path: Path) -> None:
    root = tmp_path / "result"
    for name in reversed(BOTH.indices):
        write_output(root, name, columns=COLUMNS)
    (root / "logs").mkdir()
    (root / "logs/events.jsonl").write_text("{}\n")
    moved = root.rename(tmp_path / "copy")
    results = native_counts.validate_native(moved, BOTH, 3, columns=COLUMNS, inputs=ADJUSTED)
    assert results.keys() == BOTH.indices.keys()
    for name, parts in results.items():
        assert parts == tuple(moved / f"{name}.run/parts" / part for part in ("z.parquet", "a.parquet"))
        assert list(native_counts.iter_rows(parts)) == [
            native_counts.NativeRow(f"22\t{position}\tsite\tD\td", 5 - position) for position in range(3)
        ]


def test_count_audit_accepts_legacy_quantitative_archive_but_not_mixed_generations(tmp_path: Path) -> None:
    write_output(tmp_path, legacy=True)
    result = native_counts.validate_native(tmp_path, FIRST, 3, columns=(), inputs=INPUTS)
    assert [row.count for row in native_counts.iter_rows(result["first"])] == [5, 4, 3]
    write_output(tmp_path, "second")
    with pytest.raises(ValueError, match="result policies differ"):
        native_counts.validate_native(tmp_path, BOTH, 3, columns=(), inputs=INPUTS)


def test_complete_case_is_valid_for_one_trait_only(tmp_path: Path) -> None:
    write_output(tmp_path, changes={"multi_phenotype_sample_mode": "complete-case"})
    assert native_counts.validate_native(tmp_path, FIRST, 3, columns=(), inputs=INPUTS).keys() == FIRST.indices.keys()
    write_output(tmp_path, "second")
    with pytest.raises(ValueError, match="sample selection mode"):
        native_counts.validate_native(tmp_path, BOTH, 3, columns=(), inputs=INPUTS)


@pytest.mark.parametrize(
    "changes",
    [
        {"association_mode": "regenie2_binary"},
        {"multi_phenotype_sample_mode": "unknown"},
        {"sample_count": 6},
        {"sample_set_fingerprint": preflight.fingerprint_sample_set(SAMPLES, BOTH.indices["second"])},
        {"sample_set_fingerprint": preflight.fingerprint_sample_set(SAMPLES, FIRST.indices["first"][::-1])},
        {"covariate_names": ["intercept", *reversed(COLUMNS)]},
        {"bgen": {"size": 238, "content_hash_algorithm": "opened-file-identity"}},
        {"bgen": {"size": 237.0, "content_hash_algorithm": "opened-file-identity"}},
        {"bgen": {"size": 237, "content_hash_algorithm": "sha256"}},
    ],
)
def test_inconsistent_but_internally_hashed_plan_is_rejected(tmp_path: Path, changes: dict[str, object]) -> None:
    write_output(tmp_path, columns=COLUMNS, changes=changes)
    with pytest.raises(ValueError):
        native_counts.validate_native(tmp_path, FIRST, 3, columns=COLUMNS, inputs=ADJUSTED)


@pytest.mark.parametrize("name", ["sample", "phenotype_file", "covariate_file"])
def test_rejects_wrong_input_digest_even_at_identical_length(tmp_path: Path, name: str) -> None:
    write_output(tmp_path, columns=COLUMNS)
    altered = {**ADJUSTED, name: storage.FileDigest("f" * 64, ADJUSTED[name].size_bytes)}
    with pytest.raises(ValueError, match="differs from the requested input"):
        native_counts.validate_native(tmp_path, FIRST, 3, columns=COLUMNS, inputs=altered)


def test_missing_input_identity_and_unexpected_covariates_fail(tmp_path: Path) -> None:
    write_output(tmp_path, changes={"covariate_file": {}})
    with pytest.raises(ValueError, match="input identities"):
        native_counts.validate_native(tmp_path, FIRST, 3, columns=COLUMNS, inputs=INPUTS)
    with pytest.raises(ValueError, match="Unexpected native covariate file"):
        native_counts.validate_native(tmp_path, FIRST, 3, columns=(), inputs=INPUTS)


@pytest.mark.parametrize("ranges", [((0, 1), (2, 3), (3, 4)), ((0, 2), (1, 2), (2, 3))])
def test_rejects_gaps_and_overlaps(tmp_path: Path, ranges: tuple[tuple[int, int], ...]) -> None:
    write_output(tmp_path, ranges=ranges, counts=(5, 4, 3, 2))
    with pytest.raises(ValueError, match="gaps or overlaps"):
        native_counts.validate_native(tmp_path, FIRST, 3, columns=(), inputs=INPUTS)


def test_rejects_interleaved_commits_despite_full_coverage(tmp_path: Path) -> None:
    write_output(tmp_path, files=("z.parquet", "a.parquet", "z.parquet"))
    with pytest.raises(ValueError, match="contiguous interval"):
        native_counts.validate_native(tmp_path, FIRST, 3, columns=(), inputs=INPUTS)


def test_valid_rows_do_not_bypass_manifest_part_hash(tmp_path: Path) -> None:
    write_output(tmp_path)
    path = tmp_path / "first.run/run_manifest.json"
    document = json.loads(path.read_bytes())
    document["part_sha256"]["z.parquet"] = "f" * 64
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="part_sha256"):
        native_counts.validate_native(tmp_path, FIRST, 3, columns=(), inputs=INPUTS)
