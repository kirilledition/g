"""Publishing requires complete native manifests and valid Parquet footers."""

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

from tooling.workbench import outputs

if typing.TYPE_CHECKING:
    from pathlib import Path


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
    info_filter_plan_hash: str | None = None,
) -> None:
    metadata = {b"g.output.chunk_commits": json.dumps(commits).encode("utf-8")}
    if execution_plan_hash is not None:
        metadata[b"g.output.execution_plan_hash"] = execution_plan_hash.encode("ascii")
    if info_filter_plan_hash is not None:
        metadata[b"g.output.info_filter_plan_hash"] = info_filter_plan_hash.encode("ascii")
    table = pa.table({"GENPOS": pa.array(range(row_count), type=pa.int64())}).replace_schema_metadata(metadata)
    pyarrow.parquet.write_table(table, path)


def write_manifest(fixture: OutputFixture) -> None:
    fixture.manifest_path.write_text(json.dumps(fixture.manifest), encoding="utf-8")


def completed_fixture(
    output_root: Path,
    phenotype_name: str = "trait_a",
    *,
    retained_rows: tuple[int, int] | None = None,
    plan_overrides: dict[str, object] | None = None,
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
    execution_plan: dict[str, object] = {
        "phenotype_name": phenotype_name,
        "variant_count": 4,
        "association_mode": "regenie2_linear",
        "binary_correction_plan": {"method": "score_only"},
        "association_backend": {"genotype_format": "dosage", "kind": "jax_dosage"},
        "jax_policy": {},
        "output_writer": {"parquet_part_binding": "execution_plan_hash_v1"},
    }
    if plan_overrides is not None:
        execution_plan.update(plan_overrides)
    if retained_rows is not None:
        for commit, row_count in zip(commits, retained_rows, strict=True):
            commit["row_count"] = row_count
        execution_plan["info_filter"] = {
            "policy": "bgen_posterior_float64_v1",
            "minimum_info": "0.8",
            "minimum_info_bits": "3fe999999999999a",
            "scope": "joint",
            "union_fingerprint": "sample-union",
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
    write_part(
        fixture.part_path,
        fixture.commits,
        execution_plan_hash,
        row_count=sum(retained_rows) if retained_rows is not None else 4,
        info_filter_plan_hash=execution_plan_hash if retained_rows is not None else None,
    )
    write_manifest(fixture)
    return fixture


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


def test_missing_parquet_dependency_is_reported_before_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(RuntimeError, match=r"pyarrow\.parquet.*Workbench"):
        outputs.require_parquet()


def test_module_import_does_not_load_jax_or_pyarrow() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import tooling.workbench.outputs; "
                "assert 'jax' not in sys.modules; assert 'pyarrow' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("genotype_format", ["dosage", "packed8", "mixed"])
@pytest.mark.parametrize("iteration_policy", [None, "old_policy", "dense_cap_sparse_half_v1"])
def test_approximate_firth_requires_matching_pseudo_iteration_policy(
    tmp_path: Path, genotype_format: str, iteration_policy: str | None
) -> None:
    policy: dict[str, str] = {}
    if genotype_format in ("packed8", "mixed"):
        policy["binary_firth_packed8_policy"] = "orient_numerator_before_float32_v1"
    if iteration_policy is not None:
        policy["approximate_firth_pseudo_iteration_policy"] = iteration_policy
    completed_fixture(
        tmp_path,
        plan_overrides={
            "association_mode": "regenie2_binary",
            "binary_correction_plan": {"method": "firth_approximate"},
            "association_backend": {"genotype_format": genotype_format, "kind": f"jax_{genotype_format}"},
            "jax_policy": policy,
        },
    )
    if iteration_policy == "dense_cap_sparse_half_v1":
        assert len(outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)) == 2
    else:
        with pytest.raises(ValueError, match="approximate_firth_pseudo_iteration_policy"):
            outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize(
    ("mode", "correction"), [("regenie2_linear", "firth_approximate"), ("regenie2_binary", "score_only")]
)
def test_non_firth_runs_reject_pseudo_iteration_policy(tmp_path: Path, mode: str, correction: str) -> None:
    completed_fixture(
        tmp_path,
        plan_overrides={
            "association_mode": mode,
            "binary_correction_plan": {"method": correction},
            "jax_policy": {"approximate_firth_pseudo_iteration_policy": "dense_cap_sparse_half_v1"},
        },
    )
    with pytest.raises(ValueError, match="Unexpected approximate_firth_pseudo_iteration_policy"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize("genotype_format", ["packed8", "mixed"])
@pytest.mark.parametrize("orientation", [None, "old_policy", "orient_numerator_before_float32_v1"])
def test_firth_packed_input_requires_matching_orientation(
    tmp_path: Path, genotype_format: str, orientation: str | None
) -> None:
    policy = {"approximate_firth_pseudo_iteration_policy": "dense_cap_sparse_half_v1"}
    if orientation is not None:
        policy["binary_firth_packed8_policy"] = orientation
    completed_fixture(
        tmp_path,
        plan_overrides={
            "association_mode": "regenie2_binary",
            "binary_correction_plan": {"method": "firth_approximate"},
            "association_backend": {"genotype_format": genotype_format, "kind": f"jax_{genotype_format}"},
            "jax_policy": policy,
        },
    )
    if orientation == "orient_numerator_before_float32_v1":
        assert len(outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)) == 2
    else:
        with pytest.raises(ValueError, match="binary_firth_packed8_policy"):
            outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize(
    ("mode", "correction", "genotype_format"),
    [
        ("regenie2_linear", "firth_approximate", "mixed"),
        ("regenie2_binary", "score_only", "packed8"),
        ("regenie2_binary", "firth_approximate", "dosage"),
    ],
)
def test_nonpacked_firth_paths_omit_orientation(
    tmp_path: Path, mode: str, correction: str, genotype_format: str
) -> None:
    policy: dict[str, str] = {}
    if mode == "regenie2_binary" and correction == "firth_approximate":
        policy["approximate_firth_pseudo_iteration_policy"] = "dense_cap_sparse_half_v1"
    fields: dict[str, object] = {
        "association_mode": mode,
        "binary_correction_plan": {"method": correction},
        "association_backend": {"genotype_format": genotype_format, "kind": f"jax_{genotype_format}"},
        "jax_policy": policy,
    }
    completed_fixture(tmp_path / "current", plan_overrides=fields)
    assert len(outputs.validate_completed_outputs(tmp_path / "current", ("trait_a",), 4)) == 2
    fields["jax_policy"] = {**policy, "binary_firth_packed8_policy": "orient_numerator_before_float32_v1"}
    completed_fixture(tmp_path / "unexpected", plan_overrides=fields)
    with pytest.raises(ValueError, match="Unexpected binary_firth_packed8_policy"):
        outputs.validate_completed_outputs(tmp_path / "unexpected", ("trait_a",), 4)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("association_backend", {"genotype_format": "dosage", "kind": "jax_mixed"}),
        ("association_backend", {"genotype_format": "unknown", "kind": "jax_unknown"}),
        ("association_mode", None),
        ("binary_correction_plan", {"method": "unknown"}),
        ("jax_policy", None),
    ],
)
def test_ambiguous_orientation_inputs_are_rejected(tmp_path: Path, field: str, value: object) -> None:
    completed_fixture(tmp_path, plan_overrides={field: value})
    with pytest.raises(ValueError, match=r"association_backend|association_mode|correction method|jax_policy"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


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


@pytest.mark.parametrize("row_count", [0, 1])
def test_manifest_row_count_must_match_chunk_range(tmp_path: Path, row_count: int) -> None:
    fixture = completed_fixture(tmp_path)
    fixture.commits[0]["row_count"] = row_count
    write_manifest(fixture)
    with pytest.raises(ValueError, match="inconsistent chunk range or row_count"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize("retained_rows", [(0, 0), (0, 1), (2, 2)])
def test_filtered_parts_preserve_input_coverage(tmp_path: Path, retained_rows: tuple[int, int]) -> None:
    completed_fixture(tmp_path, retained_rows=retained_rows)
    assert len(outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)) == 2


def test_per_phenotype_zero_threshold_enables_filter_without_union(tmp_path: Path) -> None:
    policy = {
        "policy": "bgen_posterior_float64_v1",
        "minimum_info": "0",
        "minimum_info_bits": "0000000000000000",
        "scope": "per-phenotype",
    }
    assert outputs.has_info_filter({"info_filter": policy}, tmp_path / "run_manifest.json")


@pytest.mark.parametrize(("stop_index", "row_count"), [(0, 0), (2, -1), (2, 3)])
def test_invalid_filtered_geometry_is_rejected(tmp_path: Path, stop_index: int, row_count: int) -> None:
    fixture = completed_fixture(tmp_path, retained_rows=(0, 0))
    fixture.commits[0].update({"variant_stop_index": stop_index, "row_count": row_count})
    write_manifest(fixture)
    with pytest.raises(ValueError, match="inconsistent chunk range or row_count"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize("filter_hash", [None, "a" * 64])
def test_empty_filtered_part_requires_matching_filter_hash(tmp_path: Path, filter_hash: str | None) -> None:
    fixture = completed_fixture(tmp_path, retained_rows=(0, 0))
    write_part(
        fixture.part_path, fixture.commits, fixture.execution_plan_hash, row_count=0, info_filter_plan_hash=filter_hash
    )
    with pytest.raises(ValueError, match="info_filter_plan_hash"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


def test_unfiltered_part_rejects_filter_hash(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    write_part(
        fixture.part_path,
        fixture.commits,
        fixture.execution_plan_hash,
        info_filter_plan_hash=fixture.execution_plan_hash,
    )
    with pytest.raises(ValueError, match="info_filter_plan_hash"):
        outputs.validate_completed_outputs(tmp_path, ("trait_a",), 4)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("policy", "unknown"),
        ("scope", "unknown"),
        ("union_fingerprint", " "),
        ("minimum_info", "nan"),
        ("minimum_info_bits", "3fe999999999999b"),
    ],
)
def test_malformed_filter_policy_cannot_authorize_empty_output(tmp_path: Path, field: str, value: str) -> None:
    fixture = completed_fixture(tmp_path, retained_rows=(0, 0))
    plan = outputs.require_json_object(fixture.manifest["execution_plan"], "fixture")
    policy = outputs.require_json_object(plan["info_filter"], "fixture")
    policy[field] = value
    write_manifest(fixture)
    with pytest.raises(ValueError, match="info_filter"):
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


def test_missing_part_binding_policy_is_rejected(tmp_path: Path) -> None:
    fixture = completed_fixture(tmp_path)
    execution_plan = outputs.require_json_object(fixture.manifest["execution_plan"], "fixture")
    execution_plan["output_writer"] = {}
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
