use std::fs::File;
use std::sync::Arc;

use arrow::array::{Array, Float32Array, Float64Array, Int32Array, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::{
    PRIMARY_PHENOTYPE, TestDirectory, TestInputs, header, initialize_manager, metadata_store, only_parquet_part,
    planned_run_directories, read_manifest, run_plan, single_chunk_plan, test_chunk, test_inputs,
};
use crate::{OutputManager, Regenie2StatisticBatch, write_regenie2_multi_trait_chunk};

fn filtered_plan(directory: &TestDirectory, inputs: &TestInputs, names: &[&str], resume: bool) -> Arc<g_plan::RunPlan> {
    let mut plan = run_plan(directory, inputs, names, resume, 1);
    let settings = Arc::get_mut(&mut plan).expect("test plan has one owner");
    settings.compute.device = g_plan::Device::Cpu;
    settings.input.minimum_info = Some(0.8);
    settings.input.info_scope = g_plan::InfoScope::PerPhenotype;
    plan
}

#[test]
fn posterior_info_validates_selection_and_retained_scores() {
    let chunk = test_chunk(&metadata_store(2), 0..2, 1);
    assert!(chunk.handle.with_regenie_info(vec![0.8], vec![true; 2]).is_err());
    assert!(chunk.handle.with_regenie_info(vec![0.8; 2], vec![true]).is_err());
    for invalid in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, f64::MAX] {
        assert!(chunk.handle.with_regenie_info(vec![0.8, invalid], vec![true; 2]).is_err());
    }
    let selected = chunk.handle.with_regenie_info(vec![0.8, f64::NAN], vec![true, false]).expect("valid selection");
    assert_eq!(selected.row_count(), 2);
    assert_eq!(selected.retained_row_count(), 1);
    assert_eq!(chunk.handle.retained_row_count(), 2);
    assert!(selected.with_regenie_info(vec![0.8; 2], vec![true; 2]).is_err());
}

#[test]
fn posterior_info_selects_full_rows_after_trait_slicing_and_preserves_empty_tail() {
    let directory = TestDirectory::new("info-trait-major");
    let names = [PRIMARY_PHENOTYPE, "trait_beta"];
    let inputs = test_inputs(&directory, &names);
    let ranges = [0..3, 3..5];
    let manager = initialize_manager(filtered_plan(&directory, &inputs, &names, false), &inputs, &names, &ranges);
    let sessions =
        manager.delivery_state_for_phenotypes(&names.map(str::to_string)).expect("writer sessions").writer_sessions;
    let store = metadata_store(5);
    // The first two values round to the same output Float32. Only the
    // second passes the comparison made by the caller in Float64.
    for (range, scores, keep) in [
        (0..3, vec![0.8_f64.next_down(), 0.8, f64::NAN], vec![false, true, false]),
        (3..5, vec![0.0, f64::NAN], vec![false; 2]),
    ] {
        let chunk = test_chunk(&store, range, 2);
        let selected = chunk.handle.with_regenie_info(scores, keep).expect("valid selection");
        write_regenie2_multi_trait_chunk(
            &sessions,
            None,
            &selected,
            Regenie2StatisticBatch::BinaryFirth(chunk.statistics),
        )
        .expect("writer accepts full input shape");
    }
    drop(sessions);
    let completed = manager.finish().expect("manager finishes");
    assert_eq!(completed.len(), 2);
    for (run, (beta, status)) in completed.iter().zip([(1.25, "failed"), (4.25, "success")]) {
        let manifest = read_manifest(&run.run_directory);
        let commits = manifest["committed_chunks"].as_array().expect("commit list");
        assert_eq!(commits.len(), 2);
        assert_eq!(commits[0]["row_count"], 1);
        assert_eq!(commits[0]["variant_stop_index"], 3);
        assert_eq!(commits[1]["row_count"], 0);
        assert_eq!(commits[1]["variant_start_index"], 3);
        assert_eq!(commits[1]["variant_stop_index"], 5);
        let part = File::open(only_parquet_part(&run.parts_directory)).expect("part opens");
        let builder = ParquetRecordBatchReaderBuilder::try_new(part).expect("metadata reads");
        let footer = builder.metadata().file_metadata();
        assert_eq!(footer.num_rows(), 1);
        for key in [crate::schema::EXECUTION_PLAN_HASH_METADATA_KEY, crate::schema::INFO_FILTER_PLAN_HASH_METADATA_KEY]
        {
            let mut hashes =
                footer.key_value_metadata().expect("footer metadata").iter().filter(|entry| entry.key == key);
            let hash = hashes.next().expect("plan hash metadata");
            assert_eq!(hash.value.as_deref(), manifest["execution_plan_hash"].as_str());
            assert!(hashes.next().is_none());
        }
        let batch = builder.build().expect("reader builds").next().expect("one batch").expect("batch reads");
        assert_eq!(batch.num_rows(), 1);
        let column = |name: &str| batch.column_by_name(name).expect("column present").as_any();
        assert_eq!(column("ID").downcast_ref::<StringArray>().expect("ID").value(0), "rs1");
        assert_eq!(column("N").downcast_ref::<Int32Array>().expect("N").value(0), 11);
        let info = column("INFO").downcast_ref::<Float32Array>().expect("INFO");
        assert!(!info.is_null(0));
        assert_eq!(info.values(), &[0.8_f32]);
        assert_eq!(column("BETA").downcast_ref::<Float64Array>().expect("BETA").values(), &[beta]);
        assert_eq!(column("CORRECTION_STATUS").downcast_ref::<StringArray>().expect("status").value(0), status);
    }

    let resumed = initialize_manager(filtered_plan(&directory, &inputs, &names, true), &inputs, &names, &ranges);
    let delivery = resumed.delivery_state_for_phenotypes(&names.map(str::to_string)).expect("resume state");
    for identifiers in &delivery.committed_chunk_identifier_sets {
        assert_eq!(identifiers.iter().copied().collect::<Vec<_>>(), [0, 3]);
    }
    drop(delivery);
    resumed.finish().expect("resumed manager finishes");
}

#[test]
fn entirely_filtered_part_resumes_only_with_the_original_cutoff() {
    let directory = TestDirectory::new("info-empty");
    let names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &names);
    let ranges = single_chunk_plan(0..2);
    let manager = initialize_manager(filtered_plan(&directory, &inputs, &names, false), &inputs, &names, &ranges);
    let sessions =
        manager.delivery_state_for_phenotypes(&names.map(str::to_string)).expect("writer sessions").writer_sessions;
    let chunk = test_chunk(&metadata_store(2), 0..2, 1);
    let selected = chunk.handle.with_regenie_info(vec![f64::NAN, 0.3], vec![false; 2]).expect("empty selection");
    write_regenie2_multi_trait_chunk(&sessions, None, &selected, Regenie2StatisticBatch::BinaryFirth(chunk.statistics))
        .expect("writer accepts empty selection");
    drop(sessions);
    let completed = manager.finish().expect("manager finishes");
    let part = File::open(only_parquet_part(&completed[0].parts_directory)).expect("part opens");
    let builder = ParquetRecordBatchReaderBuilder::try_new(part).expect("metadata reads");
    assert_eq!(builder.metadata().file_metadata().num_rows(), 0);
    assert!(builder.build().expect("reader builds").next().is_none());
    let original = read_manifest(&completed[0].run_directory);
    assert_eq!(original["committed_chunks"][0]["row_count"], 0);
    assert_eq!(original["committed_chunks"][0]["variant_stop_index"], 2);
    assert_eq!(original["execution_plan"]["info_filter"]["scope"], "per-phenotype");

    for cutoff in [Some(0.8_f64.next_up()), None] {
        let mut plan = filtered_plan(&directory, &inputs, &names, true);
        let settings = Arc::get_mut(&mut plan).expect("test plan has one owner");
        settings.input.minimum_info = cutoff;
        if cutoff.is_none() {
            settings.input.info_scope = g_plan::InfoScope::Joint;
        }
        let mut changed = OutputManager::open(plan, String::new()).expect("changed manager opens");
        changed
            .initialize(vec![header(PRIMARY_PHENOTYPE, &inputs, 2)], &ranges, false)
            .expect_err("changed filter must reject resume");
        assert_eq!(read_manifest(&completed[0].run_directory), original);
    }
    let resumed = initialize_manager(filtered_plan(&directory, &inputs, &names, true), &inputs, &names, &ranges);
    let delivery = resumed.delivery_state_for_phenotypes(&names.map(str::to_string)).expect("resume state");
    assert!(delivery.committed_chunk_identifier_sets[0].contains(&0));
    drop(delivery);
    resumed.finish().expect("resumed manager finishes");
}

#[test]
fn writer_rejects_filter_mode_mismatch_before_enqueue() {
    for filtered_run in [false, true] {
        let directory = TestDirectory::new("info-mode-mismatch");
        let names = [PRIMARY_PHENOTYPE];
        let inputs = test_inputs(&directory, &names);
        let plan = if filtered_run {
            filtered_plan(&directory, &inputs, &names, false)
        } else {
            run_plan(&directory, &inputs, &names, false, 1)
        };
        let run_directory = planned_run_directories(&plan).remove(0);
        let manager = initialize_manager(plan, &inputs, &names, &single_chunk_plan(0..2));
        let sessions =
            manager.delivery_state_for_phenotypes(&names.map(str::to_string)).expect("writer sessions").writer_sessions;
        let chunk = test_chunk(&metadata_store(2), 0..2, 1);
        let handle = if filtered_run {
            chunk.handle
        } else {
            chunk.handle.with_regenie_info(vec![0.9; 2], vec![true; 2]).expect("valid selection")
        };
        let error = write_regenie2_multi_trait_chunk(
            &sessions,
            None,
            &handle,
            Regenie2StatisticBatch::BinaryFirth(chunk.statistics),
        )
        .expect_err("must reject mismatched INFO filter");
        assert!(error.to_string().contains("INFO selection"));
        drop(sessions);
        let error = manager.finish().err().expect("the rejected chunk cannot complete the run");
        assert!(error.to_string().contains("0 committed chunks"));
        let manifest = read_manifest(&run_directory);
        assert_eq!(manifest["status"], "running");
        assert_eq!(manifest["committed_chunks"], serde_json::json!([]));
    }
}
