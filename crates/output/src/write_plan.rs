//! Output writer adapter planning.

use std::sync::Arc;

use arrow::array::{ArrayRef, PrimitiveArray};
use arrow::buffer::ScalarBuffer;
use arrow::datatypes::{ArrowNativeType, ArrowPrimitiveType, Float32Type, Float64Type, UInt8Type};

use crate::chunk::NativeChunkHandle;
use crate::error::{OutputError, OutputResult};
use crate::session::OutputWriterSession;

/// Both test columns must have the precision required by the association mode.
#[derive(Debug, PartialEq)]
pub enum Regenie2TestStatistics {
    Linear { chi_squared: Vec<f64>, log10_p_value: Vec<f64> },
    Binary { chi_squared: Vec<f32>, log10_p_value: Vec<f32> },
}

/// Owned trait-major statistic buffers handed off to the asynchronous writer.
#[derive(Debug, PartialEq)]
pub struct Regenie2StatisticBatch {
    pub trait_count: usize,
    pub variant_count: usize,
    pub beta: Vec<f32>,
    pub standard_error: Vec<f32>,
    pub test_statistics: Regenie2TestStatistics,
    pub correction_code: Option<Vec<u8>>,
}

struct Regenie2StatisticArrowArrays {
    beta: ArrayRef,
    standard_error: ArrayRef,
    chi_squared: ArrayRef,
    log10_p_value: ArrayRef,
    correction_code: Option<ArrayRef>,
}

/// Write one REGENIE statistic row to each active trait writer.
///
/// `None` selects every writer in identity order without allocating an index
/// vector. A slice selects the corresponding subset for resumed output.
///
/// # Errors
///
/// Returns an error when an active trait index is out of bounds or a writer
/// rejects the chunk.
pub fn write_regenie2_multi_trait_chunk(
    writer_sessions: &[Arc<OutputWriterSession>],
    active_trait_indices: Option<&[usize]>,
    chunk_handle: &NativeChunkHandle,
    statistic_batch: Regenie2StatisticBatch,
) -> OutputResult<()> {
    let row_count = chunk_handle.row_count();
    let active_trait_count = active_trait_indices.map_or(writer_sessions.len(), <[usize]>::len);
    let expected_value_count = row_count.checked_mul(active_trait_count).ok_or_else(|| {
        OutputError::InvalidInput("Trait-major output statistic value count exceeds platform capacity.".to_string())
    })?;
    if statistic_batch.trait_count != active_trait_count || statistic_batch.variant_count != row_count {
        return Err(OutputError::InvalidInput(format!(
            "Materialized statistic shape ({}, {}) does not match expected ({active_trait_count}, {row_count}).",
            statistic_batch.trait_count, statistic_batch.variant_count
        )));
    }
    validate_statistic_batch_lengths(&statistic_batch, expected_value_count)?;
    let statistic_arrays = build_statistic_arrow_arrays(statistic_batch);
    for active_trait_position in 0..active_trait_count {
        let trait_index = active_trait_indices.map_or(active_trait_position, |indices| indices[active_trait_position]);
        let writer_session = writer_sessions.get(trait_index).map(Arc::as_ref).ok_or_else(|| {
            OutputError::InvalidInput("Active trait index is out of bounds for writer sessions.".to_string())
        })?;
        let row_start = active_trait_position * row_count;
        writer_session.write_regenie2_native_chunk_handle_arrays(
            chunk_handle.clone(),
            statistic_arrays.beta.slice(row_start, row_count),
            statistic_arrays.standard_error.slice(row_start, row_count),
            statistic_arrays.chi_squared.slice(row_start, row_count),
            statistic_arrays.log10_p_value.slice(row_start, row_count),
            statistic_arrays
                .correction_code
                .as_ref()
                .map(|correction_code| correction_code.slice(row_start, row_count)),
        )?;
    }
    Ok(())
}

fn validate_statistic_batch_lengths(
    statistic_batch: &Regenie2StatisticBatch,
    expected_value_count: usize,
) -> OutputResult<()> {
    let [chi_squared_count, log10_p_value_count] = match &statistic_batch.test_statistics {
        Regenie2TestStatistics::Linear { chi_squared, log10_p_value } => [chi_squared.len(), log10_p_value.len()],
        Regenie2TestStatistics::Binary { chi_squared, log10_p_value } => [chi_squared.len(), log10_p_value.len()],
    };
    let observed_value_counts =
        [statistic_batch.beta.len(), statistic_batch.standard_error.len(), chi_squared_count, log10_p_value_count];
    if observed_value_counts.iter().any(|value_count| *value_count != expected_value_count) {
        return Err(OutputError::InvalidInput(format!(
            "Trait-major output statistic value counts {observed_value_counts:?} do not match expected count {expected_value_count}."
        )));
    }
    if let Some(correction_code) = statistic_batch.correction_code.as_ref()
        && correction_code.len() != expected_value_count
    {
        return Err(OutputError::InvalidInput(format!(
            "Trait-major correction-code value count {} does not match expected count {expected_value_count}.",
            correction_code.len()
        )));
    }
    Ok(())
}

fn build_statistic_arrow_arrays(statistic_batch: Regenie2StatisticBatch) -> Regenie2StatisticArrowArrays {
    let [chi_squared, log10_p_value] = match statistic_batch.test_statistics {
        Regenie2TestStatistics::Linear { chi_squared, log10_p_value } => [
            build_owned_arrow_array::<f64, Float64Type>(chi_squared),
            build_owned_arrow_array::<f64, Float64Type>(log10_p_value),
        ],
        Regenie2TestStatistics::Binary { chi_squared, log10_p_value } => [
            build_owned_arrow_array::<f32, Float32Type>(chi_squared),
            build_owned_arrow_array::<f32, Float32Type>(log10_p_value),
        ],
    };
    Regenie2StatisticArrowArrays {
        beta: build_owned_arrow_array::<f32, Float32Type>(statistic_batch.beta),
        standard_error: build_owned_arrow_array::<f32, Float32Type>(statistic_batch.standard_error),
        chi_squared,
        log10_p_value,
        correction_code: statistic_batch.correction_code.map(build_owned_arrow_array::<u8, UInt8Type>),
    }
}

fn build_owned_arrow_array<T, ArrowType>(values: Vec<T>) -> ArrayRef
where
    T: ArrowNativeType,
    ArrowType: ArrowPrimitiveType<Native = T>,
{
    Arc::new(PrimitiveArray::<ArrowType>::new(ScalarBuffer::from(values), None))
}

#[cfg(test)]
mod tests {
    use arrow::array::{Float32Array, Float64Array};

    use super::{
        Regenie2StatisticBatch, Regenie2TestStatistics, build_statistic_arrow_arrays, validate_statistic_batch_lengths,
    };

    fn statistic_batch(value_count: usize) -> Regenie2StatisticBatch {
        Regenie2StatisticBatch {
            trait_count: 1,
            variant_count: value_count,
            beta: vec![0.1; value_count],
            standard_error: vec![0.2; value_count],
            test_statistics: Regenie2TestStatistics::Binary {
                chi_squared: vec![0.25; value_count],
                log10_p_value: vec![0.3; value_count],
            },
            correction_code: Some(vec![0; value_count]),
        }
    }

    #[test]
    fn statistic_batch_accepts_exact_trait_major_shape() {
        validate_statistic_batch_lengths(&statistic_batch(4), 4).expect("matching columns are valid");
    }

    #[test]
    fn statistic_batch_rejects_each_mismatched_result_column() {
        for [effects, errors, scores, probabilities] in [[3, 4, 4, 4], [4, 3, 4, 4], [4, 4, 3, 4], [4, 4, 4, 3]] {
            for test_statistics in [
                Regenie2TestStatistics::Binary {
                    chi_squared: vec![0.25; scores],
                    log10_p_value: vec![0.3; probabilities],
                },
                Regenie2TestStatistics::Linear {
                    chi_squared: vec![0.25; scores],
                    log10_p_value: vec![0.3; probabilities],
                },
            ] {
                let batch = Regenie2StatisticBatch {
                    beta: vec![0.1; effects],
                    standard_error: vec![0.2; errors],
                    test_statistics,
                    ..statistic_batch(4)
                };
                let error =
                    validate_statistic_batch_lengths(&batch, 4).expect_err("mismatched result column must fail");
                assert!(error.to_string().contains("value counts"));
            }
        }
    }

    #[test]
    fn arrow_owns_linear_test_columns_at_full_precision() {
        let chi_squared = vec![3.84_f64, 3.84_f64.next_up()];
        let log10_p_value = vec![1.301_029_990_478_339_3, 1.301_030_019_133_829_5];
        let addresses = [chi_squared.as_ptr(), log10_p_value.as_ptr()];
        let batch = Regenie2StatisticBatch {
            test_statistics: Regenie2TestStatistics::Linear { chi_squared, log10_p_value },
            ..statistic_batch(2)
        };
        validate_statistic_batch_lengths(&batch, 2).expect("matching linear columns are valid");
        let arrays = build_statistic_arrow_arrays(batch);
        assert!(arrays.beta.as_any().is::<Float32Array>());
        assert!(arrays.standard_error.as_any().is::<Float32Array>());
        for (column, address) in [arrays.chi_squared, arrays.log10_p_value].iter().zip(addresses) {
            let values = column.as_any().downcast_ref::<Float64Array>().expect("linear tests keep doubles");
            assert_eq!(values.values().as_ptr(), address);
            assert_ne!(values.value(0).to_bits(), values.value(1).to_bits());
        }
    }

    #[test]
    fn arrow_keeps_binary_test_columns_in_single_precision() {
        let arrays = build_statistic_arrow_arrays(statistic_batch(2));
        assert!(arrays.chi_squared.as_any().is::<Float32Array>());
        assert!(arrays.log10_p_value.as_any().is::<Float32Array>());
    }

    #[test]
    fn statistic_batch_rejects_mismatched_correction_codes() {
        let mut batch = statistic_batch(4);
        batch.correction_code.as_mut().expect("test correction codes exist").pop();
        let error = validate_statistic_batch_lengths(&batch, 4).expect_err("mismatched correction codes must fail");
        assert!(error.to_string().contains("correction-code value count 3"));
    }
}
