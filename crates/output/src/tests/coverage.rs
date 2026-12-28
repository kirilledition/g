use std::ops::Range;

use serde_json::Value;

use super::{
    PRIMARY_PHENOTYPE, TestDirectory, header, initialize_manager, metadata_store, only_parquet_part,
    planned_run_directories, read_float_column, read_manifest, run_plan, single_chunk_plan, test_chunk, test_inputs,
};
use crate::{OutputError, OutputManager, Regenie2StatisticBatch, write_regenie2_multi_trait_chunk};

fn submit(manager: &OutputManager, phenotype_names: &[&str], range: Range<usize>) -> Result<(), OutputError> {
    let names = phenotype_names.iter().map(ToString::to_string).collect::<Vec<_>>();
    let delivery = manager.delivery_state_for_phenotypes(&names)?;
    let chunk = test_chunk(&metadata_store(range.end), range, names.len());
    write_regenie2_multi_trait_chunk(
        &delivery.writer_sessions,
        None,
        &chunk.handle,
        Regenie2StatisticBatch::BinaryFirth(chunk.statistics),
    )
}

#[test]
fn initialization_rejects_incomplete_plans_before_creating_output() {
    let directory = TestDirectory::new("missing-plan-tail");
    let names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &names);
    let plan = run_plan(&directory, &inputs, &names, false, 1);
    let run_directory = planned_run_directories(&plan).remove(0);
    let mut manager = OutputManager::open(plan, String::new()).expect("fresh manager opens");
    let error = manager
        .initialize(vec![header(PRIMARY_PHENOTYPE, &inputs, 3)], &single_chunk_plan(0..2), false)
        .expect_err("the declared third variant has no planned chunk");
    assert!(error.to_string().contains("covers 2 variants"), "unexpected error: {error}");
    assert!(!run_directory.exists());
}

#[test]
fn duplicate_trait_indices_reject_the_whole_batch_before_any_writer_accepts_it() {
    let directory = TestDirectory::new("duplicate-trait-index");
    let names = [PRIMARY_PHENOTYPE, "trait_beta", "trait_gamma"];
    let inputs = test_inputs(&directory, &names);
    let plan = run_plan(&directory, &inputs, &names, false, 1);
    let manager = initialize_manager(plan, &inputs, &names, &single_chunk_plan(0..1));
    let delivery = manager.delivery_state_for_phenotypes(&names.map(str::to_string)).expect("writer sessions");
    let store = metadata_store(1);
    let submit_selection = |indices: &[usize]| {
        let chunk = test_chunk(&store, 0..1, indices.len());
        write_regenie2_multi_trait_chunk(
            &delivery.writer_sessions,
            Some(indices),
            &chunk.handle,
            Regenie2StatisticBatch::BinaryFirth(chunk.statistics),
        )
    };
    for indices in [&[0, 0][..], &[1, 0, 1][..]] {
        let error = submit_selection(indices).expect_err("duplicate destinations reject the entire batch");
        assert!(matches!(error, OutputError::InvalidInput(_)));
    }
    submit_selection(&[1, 0, 2]).expect("every writer can still accept the same chunk");
    drop(delivery);
    let completed = manager.finish().expect("the retry covers all three traits");
    assert_eq!(completed.len(), names.len());
    for (run, expected) in completed.iter().zip([1.25_f64, 0.25, 2.25]) {
        let values = read_float_column(&run.parts_directory, "BETA");
        assert_eq!(values.len(), 1);
        assert_eq!(values[0].to_bits(), expected.to_bits());
    }
}

#[test]
fn partial_finish_can_only_complete_after_exact_repair() {
    let directory = TestDirectory::new("missing-chunk");
    let names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &names);
    let ranges = [0..2, 2..3];
    let plan = run_plan(&directory, &inputs, &names, false, 1);
    let run_directory = planned_run_directories(&plan).remove(0);
    let manager = initialize_manager(plan, &inputs, &names, &ranges);
    for invalid_range in [0..1, 1..2, 0..3] {
        let error = submit(&manager, &names, invalid_range).expect_err("only planned ranges can be written");
        assert!(error.to_string().contains("geometry"), "unexpected error: {error}");
    }
    submit(&manager, &names, 0..2).expect("first chunk is accepted");
    let duplicate = submit(&manager, &names, 0..2).expect_err("duplicate delivery is rejected");
    assert!(duplicate.to_string().contains("already submitted"));
    let error = manager.finish().err().expect("the missing tail prevents completion");
    assert!(error.to_string().contains("2 planned chunks"), "unexpected error: {error}");
    assert_eq!(read_manifest(&run_directory)["status"], "running");
    let part_path = only_parquet_part(&run_directory.join("parts"));
    let original_part = std::fs::read(&part_path).expect("the first chunk is recoverable");

    let resume = run_plan(&directory, &inputs, &names, true, 1);
    let resumed = initialize_manager(resume, &inputs, &names, &ranges);
    let duplicate = submit(&resumed, &names, 0..2).expect_err("recovered data cannot be overwritten");
    assert!(duplicate.to_string().contains("already submitted"));
    submit(&resumed, &names, 2..3).expect("the missing tail is accepted");
    resumed.finish().expect("recovered and new commits cover the full plan");
    let manifest = read_manifest(&run_directory);
    assert_eq!(manifest["status"], "completed");
    assert_eq!(manifest["committed_chunks"].as_array().expect("commits are a list").len(), 2);
    assert_eq!(std::fs::read(part_path).expect("the original part remains"), original_part);
}

#[test]
fn orphan_cannot_occupy_a_pending_chunk_path_or_hide_from_dataset_discovery() {
    let directory = TestDirectory::new("renamed-orphan");
    let names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &names);
    let ranges = [0..2, 2..3];
    let plan = run_plan(&directory, &inputs, &names, false, 1);
    let run_directory = planned_run_directories(&plan).remove(0);
    let manager = initialize_manager(plan, &inputs, &names, &ranges);
    submit(&manager, &names, 0..2).expect("first chunk is accepted");
    manager.finish_interrupted("SIGTERM").expect("first chunk is written");
    let mut manifest = read_manifest(&run_directory);
    manifest["committed_chunks"] = Value::Array(Vec::new());
    let manifest_path = run_directory.join("run_manifest.json");
    let original = serde_json::to_vec(&manifest).expect("orphan manifest serializes");
    std::fs::write(&manifest_path, &original).expect("orphan manifest is written");
    let part_path = only_parquet_part(&run_directory.join("parts"));
    let part_bytes = std::fs::read(&part_path).expect("orphan part is readable");
    for name in ["part_000000002.parquet", ".hidden.parquet"] {
        let renamed_path = part_path.with_file_name(name);
        std::fs::rename(&part_path, &renamed_path).expect("simulate renamed orphan");
        let resume = run_plan(&directory, &inputs, &names, true, 1);
        let mut resumed = OutputManager::open(resume, String::new()).expect("resume manager opens");
        let error = resumed
            .initialize(vec![header(PRIMARY_PHENOTYPE, &inputs, 3)], &ranges, false)
            .expect_err("the renamed part cannot be recovered safely");
        assert!(error.to_string().contains("noncanonical"), "unexpected error: {error}");
        assert_eq!(std::fs::read(&manifest_path).expect("manifest remains readable"), original);
        assert_eq!(std::fs::read(&renamed_path).expect("part remains readable"), part_bytes);
        std::fs::rename(&renamed_path, &part_path).expect("restore the original part");
    }
}

#[test]
fn resume_rejects_foreign_parts_with_identical_geometry_before_any_run_changes() {
    let directory = TestDirectory::new("foreign-part");
    let names = [PRIMARY_PHENOTYPE, "trait_beta"];
    let inputs = test_inputs(&directory, &names);
    let ranges = single_chunk_plan(0..2);
    let plan = run_plan(&directory, &inputs, &names, false, 2);
    let manager = initialize_manager(plan, &inputs, &names, &ranges);
    submit(&manager, &names, 0..2).expect("both phenotypes write the same chunk");
    let completed = manager.finish().expect("both phenotypes complete");
    let source = only_parquet_part(&completed[0].parts_directory);
    let target = only_parquet_part(&completed[1].parts_directory);
    std::fs::copy(source, &target).expect("simulate a part copied to a sibling phenotype");
    let target_manifest = completed[1].run_directory.join("run_manifest.json");
    let first_manifest = completed[0].run_directory.join("run_manifest.json");
    let first_bytes = std::fs::read(&first_manifest).expect("first manifest is readable");
    for orphan in [false, true] {
        if orphan {
            let mut manifest = read_manifest(&completed[1].run_directory);
            manifest["committed_chunks"] = Value::Array(Vec::new());
            let bytes = serde_json::to_vec(&manifest).expect("orphan manifest serializes");
            std::fs::write(&target_manifest, bytes).expect("orphan manifest is written");
        }
        let original = std::fs::read(&target_manifest).expect("second manifest is readable");
        let resume = run_plan(&directory, &inputs, &names, true, 2);
        let mut resumed = OutputManager::open(resume, String::new()).expect("resume manager opens");
        let headers = names.iter().map(|name| header(name, &inputs, 2)).collect();
        let error = resumed.initialize(headers, &ranges, false).expect_err("foreign part must be rejected");
        assert!(error.to_string().contains("execution_plan_hash"), "unexpected error: {error}");
        assert_eq!(std::fs::read(&target_manifest).expect("target remains readable"), original);
        assert_eq!(std::fs::read(&first_manifest).expect("sibling remains readable"), first_bytes);
    }
}
