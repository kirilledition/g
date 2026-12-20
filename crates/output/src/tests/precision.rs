use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float32Array, Float64Array};
use g_plan::{AssociationMode, BinaryFallbackMethod};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression, Encoding, Type as PhysicalType};

use super::{
    PRIMARY_PHENOTYPE, TestDirectory, initialize_manager, metadata_store, only_parquet_part, read_manifest, run_plan,
    single_chunk_plan, test_chunk, test_inputs,
};
use crate::{Regenie2TestStatistics, write_regenie2_multi_trait_chunk};

#[test]
fn writer_rejects_single_precision_tests_before_accepting_the_chunk() {
    let names = [PRIMARY_PHENOTYPE];
    for mode in [AssociationMode::Regenie2Linear, AssociationMode::Regenie2Binary] {
        let directory = TestDirectory::new("statistic-width");
        let inputs = test_inputs(&directory, &names);
        let mut plan = run_plan(&directory, &inputs, &names, false, 1);
        let settings = Arc::get_mut(&mut plan).expect("test plan has one owner");
        settings.association_mode = mode;
        settings.correction.method = BinaryFallbackMethod::ScoreOnly;
        let manager = initialize_manager(plan, &inputs, &names, &single_chunk_plan(0..1));
        let delivery =
            manager.delivery_state_for_phenotypes(&names.map(str::to_string)).expect("delivery is available");
        let store = metadata_store(1);
        let chunk = test_chunk(&store, 0..1, 1);
        let single = || Arc::new(Float32Array::from(vec![1.0])) as ArrayRef;
        let double = || Arc::new(Float64Array::from(vec![1.0])) as ArrayRef;
        for [chi_squared, log10_p_value] in [[single(), double()], [double(), single()], [single(), single()]] {
            let error = delivery.writer_sessions[0]
                .write_regenie2_native_chunk_handle_arrays(
                    chunk.handle.clone(),
                    single(),
                    single(),
                    chi_squared,
                    log10_p_value,
                    None,
                )
                .expect_err("narrowed statistics are rejected");
            assert!(error.to_string().contains("CHISQ and LOG10P"), "unexpected error: {error}");
        }
        write_regenie2_multi_trait_chunk(&delivery.writer_sessions, None, &chunk.handle, chunk.statistics)
            .expect("same chunk with the planned widths is accepted");
        drop(delivery);
        manager.finish().expect("only the valid chunk was accepted");
    }
}

fn assert_part(parts_directory: &Path, expected_chi_squared: &[f64], expected_log10_p: &[f64]) {
    let file = File::open(only_parquet_part(parts_directory)).expect("result part opens");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file).expect("metadata reads");
    for (name, physical_type) in [
        ("BETA", PhysicalType::FLOAT),
        ("SE", PhysicalType::FLOAT),
        ("CHISQ", PhysicalType::DOUBLE),
        ("LOG10P", PhysicalType::DOUBLE),
    ] {
        let index = reader.schema().index_of(name).expect("test column exists");
        let column = reader.metadata().row_group(0).column(index);
        assert_eq!(column.column_type(), physical_type);
        assert!(matches!(column.compression(), Compression::ZSTD(_)));
        assert!(column.encodings().any(|encoding| encoding == Encoding::BYTE_STREAM_SPLIT));
    }
    let batches = reader.build().expect("part opens").collect::<Result<Vec<_>, _>>().expect("result part reads");
    for (name, expected) in [("CHISQ", expected_chi_squared), ("LOG10P", expected_log10_p)] {
        let observed_bits = batches
            .iter()
            .flat_map(|batch| {
                let values = batch
                    .column_by_name(name)
                    .expect("column exists")
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .expect("test statistic is Float64");
                values.values().iter().map(|value| value.to_bits())
            })
            .collect::<Vec<_>>();
        assert_eq!(observed_bits, expected.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
    }
}

#[test]
fn reordered_linear_traits_and_resumed_tail_retain_every_test_statistic_bit() {
    assert_reordered_and_resumed_traits(AssociationMode::Regenie2Linear, BinaryFallbackMethod::ScoreOnly);
}

#[test]
fn reordered_score_traits_and_resumed_tail_retain_every_test_statistic_bit() {
    assert_reordered_and_resumed_traits(AssociationMode::Regenie2Binary, BinaryFallbackMethod::ScoreOnly);
}

#[test]
fn reordered_firth_traits_and_resumed_tail_retain_every_test_statistic_bit() {
    assert_reordered_and_resumed_traits(AssociationMode::Regenie2Binary, BinaryFallbackMethod::FirthApproximate);
}

fn assert_reordered_and_resumed_traits(mode: AssociationMode, method: BinaryFallbackMethod) {
    let directory = TestDirectory::new("statistic-precision");
    let names = [PRIMARY_PHENOTYPE, "trait_beta", "trait_gamma"];
    let inputs = test_inputs(&directory, &names);
    let ranges = [0..2, 2..3];
    let store = metadata_store(3);
    let chi_squared =
        [[3.841_458_81, 3.841_458_84, 0.0], [29.716_785_46, 29.716_785_52, 1.0], [0.5, 0.5_f64.next_up(), 2.0]];
    let log10_p = [
        [1.301_029_990_478_339_3, 1.301_030_019_133_829_5, 0.0],
        [7.301_029_98, 7.301_030_01, 0.7],
        [0.3, 0.3_f64.next_up(), 0.8],
    ];
    let open_manager = |resume| {
        let mut plan = run_plan(&directory, &inputs, &names, resume, 2);
        let settings = Arc::get_mut(&mut plan).expect("test plan has one owner");
        settings.association_mode = mode;
        settings.correction.method = method;
        initialize_manager(plan, &inputs, &names, &ranges)
    };
    for (resume, indices) in [(false, &[2_usize, 0][..]), (true, &[1][..])] {
        let manager = open_manager(resume);
        let delivery =
            manager.delivery_state_for_phenotypes(&names.map(str::to_string)).expect("delivery is available");
        if resume {
            for index in [0, 2] {
                assert_eq!(delivery.committed_chunk_identifier_sets[index].iter().copied().collect::<Vec<_>>(), [0, 2]);
            }
            assert!(delivery.committed_chunk_identifier_sets[1].is_empty());
        }
        for range in &ranges {
            let mut chunk = test_chunk(&store, range.clone(), indices.len());
            if method == BinaryFallbackMethod::ScoreOnly {
                chunk.statistics.correction_code = None;
            }
            chunk.statistics.test_statistics = Regenie2TestStatistics {
                chi_squared: indices
                    .iter()
                    .flat_map(|&index| chi_squared[index][range.clone()].iter().copied())
                    .collect(),
                log10_p_value: indices
                    .iter()
                    .flat_map(|&index| log10_p[index][range.clone()].iter().copied())
                    .collect(),
            };
            write_regenie2_multi_trait_chunk(&delivery.writer_sessions, Some(indices), &chunk.handle, chunk.statistics)
                .expect("trait subset writes");
        }
        drop(delivery);
        if resume {
            let completed = manager.finish().expect("completed after partial resume");
            assert_eq!(completed.len(), names.len());
            for (index, output) in completed.iter().enumerate() {
                let manifest = read_manifest(&output.run_directory);
                assert_eq!(manifest["committed_chunks"].as_array().expect("commits exist").len(), 2);
                assert_part(&output.parts_directory, &chi_squared[index], &log10_p[index]);
            }
        } else {
            manager.finish_interrupted("SIGTERM").expect("partial outputs are flushed");
        }
    }

    let completed = open_manager(true);
    completed.finish().expect("a complete run resumes without new chunks");
}
