//! Round-trip the association contracts through the real writer and strict resume.

use std::fs::{self, File};
use std::sync::Arc;

use arrow::array::{Float32Array, Float64Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;

use super::{
    PRIMARY_PHENOTYPE, TestDirectory, TestInputs, header, initialize_manager, metadata_store, only_parquet_part,
    planned_run_directories, read_manifest, run_plan, single_chunk_plan, test_chunk, test_inputs,
};
use crate::{OutputManager, Regenie2StatisticBatch, StatisticColumns, write_regenie2_multi_trait_chunk};

fn linear_plan(directory: &TestDirectory, inputs: &TestInputs, names: &[&str], resume: bool) -> Arc<g_plan::RunPlan> {
    let mut plan = run_plan(directory, inputs, names, resume, 1);
    let settings = Arc::get_mut(&mut plan).expect("test plan has one owner");
    settings.association_mode = g_plan::AssociationMode::Regenie2Linear;
    settings.correction.method = g_plan::BinaryFallbackMethod::ScoreOnly;
    plan
}

pub(super) fn linear_batch(values: &[f64]) -> Regenie2StatisticBatch {
    Regenie2StatisticBatch::Linear(StatisticColumns {
        trait_count: values.len(),
        variant_count: 1,
        beta: values.to_vec(),
        standard_error: values.iter().map(|value| value + 1.0).collect(),
        chi_squared: values.iter().map(|value| value + 2.0).collect(),
        log10_p_value: values.iter().map(|value| value + 3.0).collect(),
        correction_code: None,
    })
}

#[test]
fn cpu_linear_reduction_policy_is_unchanged() {
    let directory = TestDirectory::new("linear-cpu-policy");
    let names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &names);
    let mut plan = linear_plan(&directory, &inputs, &names, false);
    Arc::get_mut(&mut plan).expect("test plan has one owner").compute.device = g_plan::Device::Cpu;
    let run_directory = planned_run_directories(&plan).remove(0);
    let manager = initialize_manager(plan, &inputs, &names, &single_chunk_plan(0..1));
    manager.finish_interrupted("SIGTERM").expect("partial output persisted");
    let manifest = read_manifest(&run_directory);
    assert_eq!(manifest["execution_plan"]["jax_policy"]["linear_reduction_policy"], "independent_trait_reductions_v2");
}

#[test]
fn linear_reordered_resume_preserves_four_columns_beyond_float32_precision() {
    let directory = TestDirectory::new("linear-reordered-precision");
    let names = [PRIMARY_PHENOTYPE, "trait_beta", "trait_gamma"];
    let inputs = test_inputs(&directory, &names);
    let ranges = single_chunk_plan(0..1);
    let plan = linear_plan(&directory, &inputs, &names, false);
    let run_directories = planned_run_directories(&plan);
    let manager = initialize_manager(plan, &inputs, &names, &ranges);
    let delivery = manager.delivery_state_for_phenotypes(&names.map(str::to_string)).expect("initial states");
    let chunk = test_chunk(&metadata_store(1), 0..1, 2);

    // Each sentinel rounds to the preceding integer in a binary32 buffer.
    let epsilon = 2_f64.powi(-40);
    let values = [1.0 + epsilon, 5.0 + epsilon, 9.0 + epsilon];
    write_regenie2_multi_trait_chunk(
        &delivery.writer_sessions,
        Some(&[2, 0]),
        &chunk.handle,
        linear_batch(&[values[2], values[0]]),
    )
    .expect("two traits accepted");
    drop(delivery);
    manager.finish_interrupted("SIGTERM").expect("partial output persisted");

    let resumed = initialize_manager(linear_plan(&directory, &inputs, &names, true), &inputs, &names, &ranges);
    let delivery = resumed.delivery_state_for_phenotypes(&names.map(str::to_string)).expect("resumed states");
    assert!(delivery.committed_chunk_identifier_sets[0].contains(&0));
    assert!(delivery.committed_chunk_identifier_sets[1].is_empty());
    assert!(delivery.committed_chunk_identifier_sets[2].contains(&0));
    write_regenie2_multi_trait_chunk(&delivery.writer_sessions, Some(&[1]), &chunk.handle, linear_batch(&[values[1]]))
        .expect("last trait accepted");
    drop(delivery);
    resumed.finish().expect("writer finished");

    for (run_directory, beta) in run_directories.iter().zip(values) {
        let manifest = read_manifest(run_directory);
        assert_eq!(manifest["output_schema_version"], 1);
        let execution = &manifest["execution_plan"];
        assert_eq!(execution["score_dtype"], "float64");
        assert_eq!(execution["output_writer"]["result_statistic_dtype"], "float64");
        assert_eq!(execution["genotype_summary_policy"], "float64_moments_exact_constant_dosage_v2");
        assert_eq!(execution["jax_policy"]["linear_loco_policy"], "scaled_prediction_full_null_variance_v1");
        assert_eq!(execution["jax_policy"]["linear_reduction_policy"], "independent_trait_reductions_cuda4_v3");
        assert_eq!(execution["jax_policy"]["linear_variance_policy"], "explicit_residual_constant_intercept_v3");
        assert_eq!(execution["jax_policy"]["linear_score_status_policy"], "invalid_score_failed_f64_v1");
        assert_eq!(execution["jax_policy"]["linear_tail_policy"], "uniform_chisq_logtaileval_v2");
        assert!(execution["jax_policy"].get("approximate_firth_sparse_dispatch_policy").is_none());
        assert!(execution["jax_policy"].get("approximate_firth_projection_policy").is_none());
        let part = only_parquet_part(&run_directory.join("parts"));
        let batch = ParquetRecordBatchReaderBuilder::try_new(File::open(part).unwrap())
            .unwrap()
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        for (name, expected) in [("BETA", beta), ("SE", beta + 1.0), ("CHISQ", beta + 2.0), ("LOG10P", beta + 3.0)] {
            let column = batch.column_by_name(name).unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
            assert_eq!(column.value(0).to_bits(), expected.to_bits(), "{name}");
        }
        for name in ["A1FREQ", "INFO"] {
            assert!(batch.column_by_name(name).unwrap().as_any().is::<Float32Array>());
        }
    }
}

fn score_plan(directory: &TestDirectory, inputs: &TestInputs) -> Arc<g_plan::RunPlan> {
    let names = [PRIMARY_PHENOTYPE];
    let mut plan = run_plan(directory, inputs, &names, false, 1);
    Arc::get_mut(&mut plan).expect("test plan has one owner").correction.method =
        g_plan::BinaryFallbackMethod::ScoreOnly;
    plan
}

fn score_batch(trait_count: usize) -> Regenie2StatisticBatch {
    Regenie2StatisticBatch::Binary(StatisticColumns {
        trait_count,
        variant_count: 1,
        beta: vec![0.25; trait_count],
        standard_error: vec![0.5; trait_count],
        chi_squared: vec![0.75; trait_count],
        log10_p_value: vec![1.0; trait_count],
        correction_code: Some(vec![0; trait_count]),
    })
}

#[test]
fn binary_output_width_depends_on_the_plan_even_without_corrections() {
    let names = [PRIMARY_PHENOTYPE];
    let values = [("BETA", 0.25_f32), ("SE", 0.5), ("CHISQ", 0.75), ("LOG10P", 1.0)];
    for correction_code in [None, Some(0), Some(2)] {
        let directory = TestDirectory::new("binary-precision");
        let inputs = test_inputs(&directory, &names);
        let mut chunk = test_chunk(&metadata_store(1), 0..1, 1);
        let increment = if correction_code == Some(2) { 2_f64.powi(-40) } else { 0.0 };
        let (manager, statistics) = if let Some(code) = correction_code {
            let plan = run_plan(&directory, &inputs, &names, false, 1);
            let manager = initialize_manager(plan, &inputs, &names, &single_chunk_plan(0..1));
            chunk.statistics.correction_code = Some(vec![code]);
            chunk.statistics.beta[0] += increment;
            chunk.statistics.standard_error[0] += increment;
            chunk.statistics.chi_squared[0] += increment;
            chunk.statistics.log10_p_value[0] += increment;
            (manager, Regenie2StatisticBatch::BinaryFirth(chunk.statistics))
        } else {
            (
                initialize_manager(score_plan(&directory, &inputs), &inputs, &names, &single_chunk_plan(0..1)),
                score_batch(1),
            )
        };
        let delivery = manager.delivery_state_for_phenotypes(&names.map(str::to_string)).unwrap();
        write_regenie2_multi_trait_chunk(&delivery.writer_sessions, None, &chunk.handle, statistics).unwrap();
        drop(delivery);
        let completed = manager.finish().unwrap();
        let part = only_parquet_part(&completed[0].parts_directory);
        let batch = ParquetRecordBatchReaderBuilder::try_new(File::open(part).unwrap())
            .unwrap()
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        for (name, expected) in values {
            let column = batch.column_by_name(name).unwrap().as_any();
            if correction_code.is_some() {
                let observed = column.downcast_ref::<Float64Array>().unwrap().value(0);
                assert_eq!(observed.to_bits(), (f64::from(expected) + increment).to_bits(), "{name}");
            } else {
                let observed = column.downcast_ref::<Float32Array>().unwrap().value(0);
                assert_eq!(observed.to_bits(), expected.to_bits(), "{name}");
            }
        }
        for name in ["A1FREQ", "INFO"] {
            assert!(batch.column_by_name(name).unwrap().as_any().is::<Float32Array>());
        }
    }
}

#[test]
fn mismatched_result_precision_never_publishes_a_partial_batch() {
    let directory = TestDirectory::new("mismatched-precision");
    let names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &names);
    let ranges = single_chunk_plan(0..1);
    let score_directory = TestDirectory::new("mismatched-score");
    let plans = [
        linear_plan(&directory, &inputs, &names, false),
        run_plan(&directory, &inputs, &names, false, 1),
        score_plan(&score_directory, &inputs),
    ];
    let run_directories = plans.each_ref().map(|plan| planned_run_directories(plan).remove(0));
    let [linear, firth, score] = plans.map(|plan| initialize_manager(plan, &inputs, &names, &ranges));
    let mut sessions = linear.delivery_state_for_phenotypes(&names.map(str::to_string)).unwrap().writer_sessions;
    sessions.extend(firth.delivery_state_for_phenotypes(&names.map(str::to_string)).unwrap().writer_sessions);
    sessions.extend(score.delivery_state_for_phenotypes(&names.map(str::to_string)).unwrap().writer_sessions);
    let chunk = test_chunk(&metadata_store(1), 0..1, 2);
    // Each first destination accepts this batch. The second must block both writes.
    for (indices, batch) in [
        ([0, 1], linear_batch(&[1.0, 2.0])),
        ([1, 2], Regenie2StatisticBatch::BinaryFirth(chunk.statistics)),
        ([2, 1], score_batch(2)),
        ([0, 2], linear_batch(&[1.0, 2.0])),
    ] {
        let error = write_regenie2_multi_trait_chunk(&sessions, Some(&indices), &chunk.handle, batch)
            .expect_err("batch with an incompatible destination is rejected synchronously");
        assert!(error.to_string().contains("cannot be written"));
    }
    let Regenie2StatisticBatch::Linear(mut columns) = linear_batch(&[1.0]) else {
        unreachable!("test helper builds a linear batch");
    };
    columns.correction_code = Some(vec![0]);
    let error =
        write_regenie2_multi_trait_chunk(&sessions, Some(&[0]), &chunk.handle, Regenie2StatisticBatch::Linear(columns))
            .expect_err("binary correction codes are incompatible with a linear writer");
    assert!(error.to_string().contains("binary correction codes"));
    drop(sessions);
    for (manager, run_directory) in [linear, firth, score].into_iter().zip(run_directories) {
        let error = manager.finish().expect_err("an unwritten plan cannot complete");
        assert!(error.to_string().contains("0 committed chunks"));
        assert_eq!(fs::read_dir(run_directory.join("parts")).unwrap().count(), 0);
    }
}

#[test]
fn legacy_linear_output_version_rejected_before_mutation() {
    let directory = TestDirectory::new("legacy-linear-version");
    let names = [PRIMARY_PHENOTYPE];
    let inputs = test_inputs(&directory, &names);
    let ranges = single_chunk_plan(0..1);
    let plan = linear_plan(&directory, &inputs, &names, false);
    let run_directory = planned_run_directories(&plan).remove(0);
    initialize_manager(plan, &inputs, &names, &ranges).abort().unwrap();
    let mut manifest = read_manifest(&run_directory);
    manifest["output_schema_version"] = Value::from(0);
    let path = run_directory.join("run_manifest.json");
    let legacy = serde_json::to_vec(&manifest).unwrap();
    fs::write(&path, &legacy).unwrap();
    let mut manager = OutputManager::open(linear_plan(&directory, &inputs, &names, true), String::new()).unwrap();
    let error = manager
        .initialize(vec![header(PRIMARY_PHENOTYPE, &inputs, 1)], &ranges, false)
        .expect_err("old QT schema rejected");
    assert!(error.to_string().contains("output_schema_version"));
    assert_eq!(fs::read(path).unwrap(), legacy);
}
