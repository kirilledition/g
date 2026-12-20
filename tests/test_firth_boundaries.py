"""Check mixed sparse storage and late Firth overflow through production paths."""

from __future__ import annotations

import dataclasses
import json
import os
import typing

import numpy as np
import polars as pl
import pytest

import g._core
import tests.parity.harness as parity
import tests.test_firth_allele_symmetry as symmetry
import tests.test_regenie2_binary_pipeline as pipeline
from g import types
from g.compute.regenie2_binary.firth.batch import compute

if typing.TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("use_cuda_components", [False, True])
def test_mixed_sparse_storage_preserves_carrier_likelihood(*, use_cuda_components: bool) -> None:
    """Compare both sides of compact-storage capacity against independent sparse fits."""
    if use_cuda_components and os.environ.get("GWAS_ENGINE_TEST_NATIVE_CUDA_FIRTH") != "1":
        pytest.skip("Native CUDA cases require an initialized Firth FFI target in this process.")
    carrier_counts = [63, 64, 65]
    assert compute.SPARSE_FIRTH_CARRIER_CAPACITY == 64
    template = pipeline.build_over_capacity_sparse_fixture()
    sample_count = template.genotype_matrix_by_variant.shape[1]
    genotypes = np.stack(
        [np.concatenate([np.zeros(sample_count - count), np.full(count, 0.75)]) for count in carrier_counts]
    )
    fixture = dataclasses.replace(
        template,
        genotype_matrix_by_variant=genotypes,
        sparse_candidate_mask=np.ones(len(carrier_counts), dtype=np.bool_),
    )
    config = pipeline.build_binary_kernel_config(candidate_capacity=len(carrier_counts), batch_size=1)
    config = dataclasses.replace(
        config,
        approximate_firth=dataclasses.replace(config.approximate_firth, use_cuda_components=use_cuda_components),
    )
    threshold = config.approximate_firth.sparse_carrier_dosage_threshold
    np.testing.assert_array_equal(np.count_nonzero(genotypes > threshold, axis=1), carrier_counts)
    prepared = pipeline.prepare_firth_pipeline(fixture=fixture, kernel_config=config)
    observed = pipeline.run_production_firth_pipeline(
        prepared=prepared,
        firth_se=False,
        p_threshold=1.0,
        kernel_config=config,
        chromosome_state=prepared.chromosome_state,
    )
    if use_cuda_components:
        assert {device.platform for device in observed.association.beta.devices()} == {"gpu"}
    assert int(np.asarray(observed.firth_candidate_count)) == observed.firth_candidate_capacity == len(carrier_counts)
    np.testing.assert_array_equal(
        np.asarray(observed.association.correction_code),
        np.full((1, len(carrier_counts)), types.BinaryCorrectionCode.FIRTH_SUCCESS.value, dtype=np.uint8),
    )
    references: list[pipeline.FirthReferenceResult] = []
    for index in range(len(carrier_counts)):
        reference = pipeline.compute_firth_reference(
            prepared=prepared, trait_index=0, variant_index=index, sparse_correction=True
        )
        dense = pipeline.compute_firth_reference(
            prepared=prepared, trait_index=0, variant_index=index, sparse_correction=False
        )
        assert abs(reference.beta - dense.beta) > 1.0e-3
        references.append(reference)
    pipeline.assert_firth_association_matches_references(observed.association, [references])


def run_capacity_attempt(directory: Path, output: Path, capacity: int) -> g._core.cli.NativeCliRunResult:
    """Execute a fresh two-variant-block scan while keeping the input files fixed."""
    config = directory / f"capacity-{capacity}.toml"
    config.write_text(
        f"""[input]
bgen = {json.dumps(str(directory / "flip.bgen"))}
sample = {json.dumps(str(directory / "flip.sample"))}
pheno_file = {json.dumps(str(directory / "traits.tsv"))}
pheno_columns = ["strong"]
covar_file = {json.dumps(str(directory / "covariates.tsv"))}
covar_columns = ["balance"]
pred = {json.dumps(str(directory / "pred.list"))}

[trait]
trait_type = "binary"
bsize = 2
[binary]
fallback_method = "firth_approximate"
p_threshold = 0.05
[compute]
device = {json.dumps(os.environ.get("G_REGENIE_PARITY_DEVICE", "cpu"))}
firth_batch_size = 1
firth_candidate_capacity = {capacity}
[output]
out = {json.dumps(str(output))}
output_run_directory = {json.dumps(str(output))}
writer_threads = 1
resume = false
[diagnostics]
telemetry = "off"
""",
        encoding="utf-8",
    )
    return g._core.cli.run(["regenie", "--config", str(config)])


def test_late_firth_overflow_rejects_chunk_and_fresh_run_recovers_all_rows(tmp_path: Path) -> None:
    """Overflow only in the last block, then prove recovery without reusing the partial run."""
    # For the strong trait, 80 of the first 120 participants are cases. The
    # control genotype selects exactly 40 cases and 40 controls, giving score zero.
    associated = [(204, 51)] * 120 + [(255, 0)] * 80
    control = [(204, 51)] * 40 + [(255, 0)] * 40 + [(204, 51)] * 40 + [(255, 0)] * 80
    # Allow preceding blocks to cross several writer part boundaries.
    selected = [True, False] * 32 + [True, True]
    identifiers = [f"v{index:04d}" for index in range(len(selected))]
    variants = [
        symmetry.encode_variant(
            identifier.encode("ascii"), 100001 + index, b"A", b"G", associated if chosen else control
        )
        for index, (identifier, chosen) in enumerate(zip(identifiers, selected, strict=True))
    ]
    symmetry.write_binary_inputs(tmp_path, variants)
    failed_root = tmp_path / "overflow"
    failure = run_capacity_attempt(tmp_path, failed_root, 1)
    message = "".join((*failure.stderr_chunks, *failure.stdout_chunks))
    assert failure.exit_code != 0, message
    assert "Firth candidate count 2 exceeded the static aggregate capacity of 1" in message
    assert "firth_candidate_capacity" in message
    (failed_manifest,) = failed_root.glob("*.run/run_manifest.json")
    assert json.loads(failed_manifest.read_text(encoding="utf-8"))["status"] != "completed"

    recovered_root = tmp_path / "fresh"
    success = run_capacity_attempt(tmp_path, recovered_root, 2)
    assert success.exit_code == 0, "".join((*success.stderr_chunks, *success.stdout_chunks))
    (completed_manifest,) = recovered_root.glob("*.run/run_manifest.json")
    assert json.loads(completed_manifest.read_text(encoding="utf-8"))["status"] == "completed"
    recovered = parity.read_direct_parquet_dataset(recovered_root).sort("GENPOS")
    assert recovered["ID"].to_list() == identifiers
    assert recovered["CORRECTION_STATUS"].to_list() == ["success"] * len(selected)
    symmetry.assert_successful_binary_statistics(recovered)
    assert recovered["CORRECTION_METHOD"].to_list() == [
        "firth_approximate" if chosen else "score" for chosen in selected
    ]

    # An aborted writer may have flushed whole earlier blocks. No part may
    # contain any rows from the rejected block or truncate a successful block.
    committed: list[str] = []
    for path in sorted(failed_root.glob("*.run/parts/*.parquet")):
        part = pl.read_parquet(path)
        assert part.height > 0 and part.height % 2 == 0
        committed.extend(part["ID"].to_list())
        assert part["CORRECTION_STATUS"].to_list() == ["success"] * part.height
    assert len(committed) <= len(identifiers) - 2
    assert committed == identifiers[: len(committed)]
