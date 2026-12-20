"""Publishing requires complete native manifests and validated Step 2 data pages."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import typing
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet
import pytest

from tooling.workbench import association_rows, manifest, outputs

if typing.TYPE_CHECKING:
    from pathlib import Path

QUANTITATIVE_TYPES = {"BETA": "float32", "SE": "float32", "CHISQ": "float64", "LOG10P": "float64"}


@dataclass(frozen=True)
class OutputFixture:
    output_root: Path
    manifest_path: Path
    part_path: Path
    manifest: dict[str, object]
    execution_plan_hash: str
    commits: list[dict[str, object]]


def write_part(
    path: Path,
    commits: list[dict[str, object]],
    execution_plan_hash: str | None,
    row_count: int = 4,
    *,
    schema: pa.Schema = association_rows.QUANTITATIVE_SCHEMA,
) -> None:
    metadata = {b"g.output.chunk_commits": json.dumps(commits).encode("utf-8")}
    if execution_plan_hash is not None:
        metadata[b"g.output.execution_plan_hash"] = execution_plan_hash.encode("ascii")
    columns = {
        "CHROM": ["22"] * row_count,
        "GENPOS": list(range(1, row_count + 1)),
        "ID": [f"variant-{index}" for index in range(row_count)],
        "ALLELE0": ["A"] * row_count,
        "ALLELE1": ["G"] * row_count,
        "A1FREQ": [0.5] * row_count,
        "INFO": [1.0] * row_count,
        "N": [8] * row_count,
        "BETA": [0.0] * row_count,
        "SE": [1.0] * row_count,
        "CHISQ": [0.0] * row_count,
        "LOG10P": [0.0] * row_count,
        "CORRECTION_METHOD": ["score"] * row_count,
        "CORRECTION_STATUS": ["success"] * row_count,
    }
    table = pa.table(columns, schema=schema).replace_schema_metadata(metadata)
    pyarrow.parquet.write_table(table, path, row_group_size=2, write_page_checksum=True)


def write_manifest(fixture: OutputFixture) -> None:
    fixture.manifest_path.write_text(json.dumps(fixture.manifest), encoding="utf-8")


def completed_fixture(
    output_root: Path,
    phenotype_name: str = "trait_a",
    *,
    correction: manifest.FallbackMethod | None = None,
    statistic_types: dict[str, object] | None = None,
) -> OutputFixture:
    run_directory = output_root / f"{phenotype_name}.run"
    parts_directory = run_directory / "parts"
    parts_directory.mkdir(parents=True)
    commits: list[dict[str, object]] = [
        {
            "chunk_identifier": 0,
            "variant_start_index": 0,
            "variant_stop_index": 2,
            "row_count": 2,
            "chunk_file_name": "part_000000000_000000002.parquet",
        },
        {
            "chunk_identifier": 2,
            "variant_start_index": 2,
            "variant_stop_index": 4,
            "row_count": 2,
            "chunk_file_name": "part_000000000_000000002.parquet",
        },
    ]
    binary = correction is not None
    if statistic_types is None:
        statistic_types = (
            {"result_statistic_dtype": "float32"} if binary else {"result_statistic_dtypes": QUANTITATIVE_TYPES}
        )
    execution_plan = {
        "phenotype_name": phenotype_name,
        "variant_count": 4,
        "sample_count": 8,
        "association_mode": "regenie2_binary" if binary else "regenie2_linear",
        "binary_correction_plan": {
            "method": correction or "score_only",
            "p_threshold": 0.05000000074505806,
        },
        "output_writer": {"parquet_part_binding": "execution_plan_hash_sha256_v2", **statistic_types},
    }
    plan_bytes = json.dumps(execution_plan, separators=(",", ":"), sort_keys=True).encode("utf-8")
    execution_plan_hash = hashlib.sha256(plan_bytes).hexdigest()
    fixture = OutputFixture(
        output_root=output_root,
        manifest_path=run_directory / "run_manifest.json",
        part_path=parts_directory / "part_000000000_000000002.parquet",
        manifest={
            "status": "completed",
            "execution_plan": execution_plan,
            "execution_plan_hash": execution_plan_hash,
            "committed_chunks": commits,
        },
        execution_plan_hash=execution_plan_hash,
        commits=commits,
    )
    schema = association_rows.BINARY_SCHEMA if binary else association_rows.QUANTITATIVE_SCHEMA
    write_part(fixture.part_path, fixture.commits, execution_plan_hash, schema=schema)
    record_part_digest(fixture)
    return fixture


def record_part_digest(fixture: OutputFixture) -> None:
    fixture.manifest["part_sha256"] = {
        fixture.part_path.name: hashlib.sha256(fixture.part_path.read_bytes()).hexdigest()
    }
    write_manifest(fixture)


def test_valid_grouped_parts_hash_all_files_and_both_traits(tmp_path: Path) -> None:
    first = completed_fixture(tmp_path)
    second = completed_fixture(tmp_path, "trait_b")
    log_path = tmp_path / "execution.log"
    log_path.write_text("completed\n", encoding="utf-8")

    identities = outputs.validate_completed_outputs(tmp_path, ("trait_a", "trait_b"), 4)

    expected_paths = (first.manifest_path, first.part_path, second.manifest_path, second.part_path, log_path)
    assert {identity.relative_path for identity in identities} == {
        path.relative_to(tmp_path).as_posix() for path in expected_paths
    }
    assert [identity.relative_path for identity in identities] == sorted(
        identity.relative_path for identity in identities
    )
    for identity in identities:
        content = (tmp_path / identity.relative_path).read_bytes()
        assert identity.sha256 == hashlib.sha256(content).hexdigest()
        assert identity.size_bytes == len(content)


def test_module_import_does_not_load_jax_or_pyarrow() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import tooling.workbench.outputs; "
            "assert 'jax' not in sys.modules; assert 'pyarrow' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_valid_footer_with_genpos_only_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    table = pyarrow.parquet.read_table(fixture.part_path).select(["GENPOS"])
    pyarrow.parquet.write_table(table, fixture.part_path)
    record_part_digest(fixture)
    with pytest.raises(ValueError, match="Parquet schema"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize(
    "correction", [None, manifest.FallbackMethod.SCORE_ONLY, manifest.FallbackMethod.FIRTH_APPROXIMATE]
)
@pytest.mark.parametrize("name", ["BETA", "SE", "CHISQ", "LOG10P"])
def test_statistic_precision_is_bound_to_model_even_with_matching_hashes(
    tmp_path: Path, correction: manifest.FallbackMethod | None, name: str
) -> None:
    fixture = completed_fixture(tmp_path, correction=correction)
    outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)
    table = pyarrow.parquet.read_table(fixture.part_path)
    quantitative_test = correction is None and name in ("CHISQ", "LOG10P")
    assert table.schema.field(name).type == (pa.float64() if quantitative_test else pa.float32())
    replacement = pa.field(name, pa.float32() if quantitative_test else pa.float64(), nullable=False)
    changed = table.cast(table.schema.set(table.schema.get_field_index(name), replacement))
    pyarrow.parquet.write_table(changed, fixture.part_path)
    record_part_digest(fixture)
    with pytest.raises(ValueError, match="Parquet schema"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize(
    ("correction", "writer"),
    [
        (None, {}),
        (None, {"result_statistic_dtype": "float32"}),
        (None, {"result_statistic_dtypes": {**QUANTITATIVE_TYPES, "CHISQ": "float32"}}),
        (None, {"result_statistic_dtypes": QUANTITATIVE_TYPES, "result_statistic_dtype": "float32"}),
        (manifest.FallbackMethod.SCORE_ONLY, {"result_statistic_dtypes": QUANTITATIVE_TYPES}),
        (manifest.FallbackMethod.FIRTH_APPROXIMATE, {"result_statistic_dtype": "float64"}),
        (manifest.FallbackMethod.SCORE_ONLY, {"result_statistic_dtype": "float32", "result_statistic_dtypes": None}),
    ],
)
def test_inconsistent_writer_types_are_rejected_before_reading_parts(
    tmp_path: Path, correction: manifest.FallbackMethod | None, writer: dict[str, object]
) -> None:
    completed_fixture(tmp_path, correction=correction, statistic_types=writer)
    with pytest.raises(ValueError, match="result_statistic_dtype"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_legacy_quantitative_parts_are_for_read_only_audits(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path, statistic_types={"result_statistic_dtype": "float32"})
    analysis = manifest.Analysis(manifest.TraitType.QUANTITATIVE, ("trait_a",), (), None, None)
    with pytest.raises(ValueError, match="Parquet schema"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4, analysis=analysis, allow_legacy_quantitative=True)
    write_part(fixture.part_path, fixture.commits, fixture.execution_plan_hash, schema=association_rows.BINARY_SCHEMA)
    record_part_digest(fixture)
    outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4, analysis=analysis, allow_legacy_quantitative=True)
    with pytest.raises(ValueError, match="result_statistic_dtypes"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4, analysis=analysis)


def test_mixed_score_models_require_separate_runs(tmp_path: Path) -> None:
    completed_fixture(tmp_path)
    completed_fixture(tmp_path, "trait_b", correction=manifest.FallbackMethod.SCORE_ONLY)
    with pytest.raises(ValueError, match="result policies differ"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a", "trait_b"), 4)


def test_inferred_arrow_types_cannot_mask_physical_widths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = completed_fixture(tmp_path)
    write_part(fixture.part_path, fixture.commits, fixture.execution_plan_hash, schema=association_rows.BINARY_SCHEMA)
    record_part_digest(fixture)
    monkeypatch.setattr(pyarrow.parquet.ParquetFile, "schema_arrow", association_rows.QUANTITATIVE_SCHEMA)
    with pytest.raises(ValueError, match="physical Parquet type for CHISQ"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_changed_plan_with_unchanged_footer_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    plan = outputs.require_json_object(fixture.manifest["execution_plan"], "fixture")
    plan["sample_count"] = 12
    write_manifest(fixture)
    with pytest.raises(ValueError, match="execution_plan_hash"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_plan_hash_preserves_native_float_spellings(tmp_path: Path) -> None:
    path = tmp_path / "run_manifest.json"
    # Rust serializes the f32 kernel defaults after expansion into serde_json::Value.
    path.write_text(
        '{"tiny": 9.99999993922529e-9, "path": "é a", "settings": [0.0001, 0.00005, 9.999999974752427e-7, true]}'
    )
    compact = outputs.compact_plan_json(outputs.read_output_manifest(path).contents)
    assert compact == '{"path":"é a","settings":[0.0001,0.00005,9.999999974752427e-7,true],"tiny":9.99999993922529e-9}'


def test_firth_threshold_must_match_native_float32_exactly(tmp_path: Path) -> None:
    completed_fixture(tmp_path, correction=manifest.FallbackMethod.FIRTH_APPROXIMATE)

    def analysis(threshold: float) -> manifest.Analysis:
        return manifest.parse_analysis(
            {
                "trait_type": "binary",
                "phenotype_columns": ["trait_a"],
                "covariate_columns": [],
                "binary": {"fallback_method": "firth_approximate", "p_threshold": threshold},
            }
        )

    outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4, analysis=analysis(0.05))
    with pytest.raises(ValueError, match="Firth threshold"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4, analysis=analysis(0.050000004))


@pytest.mark.parametrize("digests", [None, {}, {"unexpected.parquet": "a" * 64}])
def test_missing_or_foreign_part_digest_is_rejected(tmp_path: Path, digests: object) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.manifest["part_sha256"] = digests
    write_manifest(fixture)
    with pytest.raises(ValueError, match="part_sha256"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_manifest_changed_before_inventory_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = completed_fixture(tmp_path)
    original = outputs.read_output_manifest

    def change_after_read(path: Path) -> outputs.OutputManifest:
        snapshot = original(path)
        fixture.manifest["status"] = "running"
        write_manifest(fixture)
        return snapshot

    monkeypatch.setattr(outputs, "read_output_manifest", change_after_read)
    with pytest.raises(ValueError, match="manifest changed"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_valid_parquet_with_changed_variant_key_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    table = pyarrow.parquet.read_table(fixture.part_path)
    table = table.set_column(2, table.schema.field("ID"), pa.array(["new", "b", "c", "d"]))
    pyarrow.parquet.write_table(table, fixture.part_path)
    with pytest.raises(ValueError, match="part_sha256"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_only_matching_recovery_receipts_are_allowed(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    receipt = fixture.part_path.with_name(f".{fixture.part_path.name}.sha256")
    receipt.write_text(hashlib.sha256(fixture.part_path.read_bytes()).hexdigest())
    outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)
    receipt.write_text("0" * 64)
    with pytest.raises(ValueError, match="part_sha256"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_corrupted_page_with_intact_footer_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    metadata = pyarrow.parquet.read_metadata(fixture.part_path)
    column = metadata.row_group(1).column(4)
    content = bytearray(fixture.part_path.read_bytes())
    content[column.data_page_offset] = 0
    fixture.part_path.write_bytes(content)
    record_part_digest(fixture)
    assert pyarrow.parquet.read_metadata(fixture.part_path).num_rows == 4
    with pytest.raises(ValueError, match="Cannot decode Parquet part"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CORRECTION_METHOD", "firth_approximate"),
        ("CORRECTION_STATUS", "unknown"),
        ("CORRECTION_STATUS", "failed"),
        ("N", 9),
        ("N", 0),
        ("GENPOS", -1),
        ("A1FREQ", 1.1),
        ("INFO", float("nan")),
        ("BETA", float("inf")),
        ("SE", 0.0),
        ("CHISQ", -1.0),
        ("LOG10P", float("nan")),
    ],
)
def test_invalid_value_in_later_row_group_is_rejected(tmp_path: Path, name: str, value: object) -> None:
    fixture = completed_fixture(tmp_path)
    table = pyarrow.parquet.read_table(fixture.part_path)
    rows = table.to_pylist()
    rows[-1][name] = value
    pyarrow.parquet.write_table(pa.Table.from_pylist(rows, schema=table.schema), fixture.part_path, row_group_size=2)
    record_part_digest(fixture)
    with pytest.raises(ValueError, match="Invalid"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_failed_scores_and_firth_failures_are_preserved(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path, correction=manifest.FallbackMethod.FIRTH_APPROXIMATE)
    table = pyarrow.parquet.read_table(fixture.part_path)
    rows = table.to_pylist()
    rows[0].update(CORRECTION_METHOD="firth_approximate")
    rows[1].update(CORRECTION_METHOD="firth_approximate", BETA=float("nan"))
    rows[2].update(N=0, A1FREQ=0.0, INFO=None, BETA=float("nan"))
    for row in rows[1:]:
        row.update(CORRECTION_STATUS="failed", SE=float("nan"), CHISQ=float("nan"), LOG10P=float("nan"))
    pyarrow.parquet.write_table(pa.Table.from_pylist(rows, schema=table.schema), fixture.part_path)
    record_part_digest(fixture)
    outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)
    analysis = manifest.Analysis(manifest.TraitType.QUANTITATIVE, ("trait_a",), (), None, None)
    with pytest.raises(ValueError, match="requested analysis"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4, analysis=analysis)


def test_missing_trait_manifest_is_rejected(tmp_path: Path) -> None:
    completed_fixture(tmp_path)
    with pytest.raises(ValueError, match="manifest count"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a", "trait_b"), 4)


def test_running_attempt_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.manifest["status"] = "running"
    write_manifest(fixture)
    with pytest.raises(ValueError, match="not completed"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_unexpected_or_duplicate_trait_is_rejected(tmp_path: Path) -> None:
    completed_fixture(tmp_path)
    duplicate = completed_fixture(tmp_path, "trait_b")
    duplicate.manifest["execution_plan"] = {"phenotype_name": "trait_a", "variant_count": 4}
    write_manifest(duplicate)
    with pytest.raises(ValueError, match="unexpected or duplicate phenotype"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a", "trait_b"), 4)


@pytest.mark.parametrize("variant_count", [True, 5, "4"])
def test_manifest_variant_count_must_match_input(tmp_path: Path, variant_count: object) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.manifest["execution_plan"] = {"phenotype_name": "trait_a", "variant_count": variant_count}
    write_manifest(fixture)
    with pytest.raises(ValueError, match="variant_count"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize(
    "file_name", ["../outside.parquet", "/tmp/outside.parquet", "nested\\part.parquet", "bad\x00.parquet"]
)
def test_commit_path_traversal_is_rejected(tmp_path: Path, file_name: str) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.commits[0]["chunk_file_name"] = file_name
    write_manifest(fixture)
    with pytest.raises(ValueError, match="unsafe Parquet part"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_missing_committed_part_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.part_path.unlink()
    with pytest.raises(ValueError, match="missing or unexplained"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_unexplained_parquet_outside_trait_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    (tmp_path / "unreferenced.parquet").write_bytes(fixture.part_path.read_bytes())
    with pytest.raises(ValueError, match="unexplained Parquet"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_uncommitted_staging_file_in_parts_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    (fixture.part_path.parent / "unfinished.tmp").write_bytes(b"in progress")
    with pytest.raises(ValueError, match="missing or unexplained"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_chunk_gap_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.commits[1].update({"chunk_identifier": 3, "variant_start_index": 3, "row_count": 1})
    write_manifest(fixture)
    with pytest.raises(ValueError, match="gaps or overlaps"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_chunk_overlap_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.commits[1].update({"chunk_identifier": 1, "variant_start_index": 1, "row_count": 3})
    write_manifest(fixture)
    with pytest.raises(ValueError, match="gaps or overlaps"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_truncated_chunk_range_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.commits.pop()
    write_manifest(fixture)
    with pytest.raises(ValueError, match="full variant range"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_duplicate_chunk_identifier_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.commits.append(fixture.commits[0].copy())
    write_manifest(fixture)
    with pytest.raises(ValueError, match="duplicate chunk identifiers"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_manifest_row_count_must_match_chunk_range(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.commits[0]["row_count"] = 1
    write_manifest(fixture)
    with pytest.raises(ValueError, match="inconsistent chunk range or row_count"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_actual_parquet_rows_must_match_manifest(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    write_part(fixture.part_path, fixture.commits, fixture.execution_plan_hash, row_count=3)
    with pytest.raises(ValueError, match="footer row count"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_actual_parquet_chunk_commits_must_match_manifest(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    changed_commits = [entry.copy() for entry in fixture.commits]
    changed_commits[0]["chunk_file_name"] = "different.parquet"
    write_part(fixture.part_path, changed_commits, fixture.execution_plan_hash)
    with pytest.raises(ValueError, match="footer chunk commits differ"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_sibling_part_with_identical_commits_is_rejected(tmp_path: Path) -> None:
    first = completed_fixture(tmp_path)
    second = completed_fixture(tmp_path, "trait_b")
    second.part_path.write_bytes(first.part_path.read_bytes())
    with pytest.raises(ValueError, match="execution_plan_hash"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a", "trait_b"), 4)


def test_missing_footer_plan_hash_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    write_part(fixture.part_path, fixture.commits, None)
    with pytest.raises(ValueError, match="execution_plan_hash"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize("writer", [{}, {"parquet_part_binding": "execution_plan_hash_v1"}])
def test_missing_or_legacy_part_binding_policy_is_rejected(tmp_path: Path, writer: dict[str, str]) -> None:
    fixture = completed_fixture(tmp_path)
    execution_plan = outputs.require_json_object(fixture.manifest["execution_plan"], "fixture")
    execution_plan["output_writer"] = writer
    write_manifest(fixture)
    with pytest.raises(ValueError, match="parquet_part_binding"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize("plan_hash", [None, "bad", "g" * 64, 123])
def test_malformed_manifest_plan_hash_is_rejected(tmp_path: Path, plan_hash: object) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.manifest["execution_plan_hash"] = plan_hash
    write_manifest(fixture)
    with pytest.raises(ValueError, match="execution_plan_hash"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_parquet_without_native_commit_metadata_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    pyarrow.parquet.write_table(pa.table({"GENPOS": [0, 1, 2, 3]}), fixture.part_path)
    with pytest.raises(ValueError, match=r"missing g\.output\.chunk_commits"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize("content", [b"", b"PAR1", b"BAD!data\x04\x00\x00\x00PAR1", b"PAR1data\xff\xff\xff\xffPAR1"])
def test_truncated_or_invalid_parquet_is_rejected(tmp_path: Path, content: bytes) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.part_path.write_bytes(content)
    with pytest.raises(ValueError, match="Parquet part"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_output_file_symlink_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    (tmp_path / "linked.log").symlink_to(fixture.manifest_path)
    with pytest.raises(ValueError, match="symlink"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_output_directory_symlink_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    (tmp_path / "linked-directory").symlink_to(fixture.part_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_output_root_symlink_is_rejected(tmp_path: Path) -> None:
    output_root = tmp_path / "actual"
    completed_fixture(output_root)
    alias = tmp_path / "alias"
    alias.symlink_to(output_root, target_is_directory=True)
    with pytest.raises(ValueError, match="without symlinks"):
        outputs.validate_completed_outputs(alias, ("trait_a",), 4)
