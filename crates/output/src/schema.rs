use std::sync::{Arc, LazyLock};

use arrow::datatypes::{DataType, Field, Schema};

pub(crate) const INFO_FILTER_PLAN_HASH_METADATA_KEY: &str = "g.output.info_filter_plan_hash";
pub(crate) const CHUNK_COMMITS_METADATA_KEY: &str = "g.output.chunk_commits";
pub(crate) const EXECUTION_PLAN_HASH_METADATA_KEY: &str = "g.output.execution_plan_hash";

/// All chunks of a Firth run use the same schema, even when none of the
/// markers in a chunk reaches the correction threshold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OutputMode {
    Linear,
    BinaryScore,
    BinaryFirth,
}

impl OutputMode {
    pub(crate) const fn from_run_plan(plan: &g_plan::RunPlan) -> Self {
        match (plan.association_mode, plan.correction.method) {
            (g_plan::AssociationMode::Regenie2Linear, _) => Self::Linear,
            (g_plan::AssociationMode::Regenie2Binary, g_plan::BinaryFallbackMethod::ScoreOnly) => Self::BinaryScore,
            (g_plan::AssociationMode::Regenie2Binary, g_plan::BinaryFallbackMethod::FirthApproximate) => {
                Self::BinaryFirth
            }
        }
    }
}

/// Association precision is chosen once by the run plan. The same contract
/// governs the hashed manifest, resume inspection and asynchronous writers.
pub(crate) struct OutputSchema {
    pub(crate) version: i64,
    pub(crate) statistic_dtype: &'static str,
    pub(crate) genotype_summary_policy: &'static str,
    pub(crate) chunk: Arc<Schema>,
    pub(crate) parquet_record_batch: Arc<Schema>,
}

impl OutputSchema {
    fn new(
        version: i64,
        arrow_data_type: DataType,
        statistic_dtype: &'static str,
        genotype_summary_policy: &'static str,
    ) -> Self {
        let chunk = Arc::new(build_regenie_step2_chunk_schema(arrow_data_type));
        let parquet_record_batch = Arc::new(build_regenie_step2_parquet_record_batch_schema(&chunk));
        Self { version, statistic_dtype, genotype_summary_policy, chunk, parquet_record_batch }
    }

    pub(crate) fn for_mode(mode: OutputMode) -> &'static Self {
        static LINEAR: LazyLock<OutputSchema> = LazyLock::new(|| {
            OutputSchema::new(1, DataType::Float64, "float64", "float64_moments_exact_constant_dosage_v2")
        });
        const BINARY_SUMMARY: &str = "float64_moments_exact_constant_dosage_until_float32_boundary_v2";
        static BINARY_SCORE: LazyLock<OutputSchema> =
            LazyLock::new(|| OutputSchema::new(0, DataType::Float32, "float32", BINARY_SUMMARY));
        static BINARY_FIRTH: LazyLock<OutputSchema> =
            LazyLock::new(|| OutputSchema::new(2, DataType::Float64, "float64", BINARY_SUMMARY));
        match mode {
            OutputMode::Linear => &LINEAR,
            OutputMode::BinaryScore => &BINARY_SCORE,
            OutputMode::BinaryFirth => &BINARY_FIRTH,
        }
    }
}

fn build_regenie_step2_chunk_schema(statistic_data_type: DataType) -> Schema {
    Schema::new(vec![
        Field::new("CHROM", DataType::Utf8, false),
        Field::new("GENPOS", DataType::Int64, false),
        Field::new("ID", DataType::Utf8, false),
        Field::new("ALLELE0", DataType::Utf8, false),
        Field::new("ALLELE1", DataType::Utf8, false),
        Field::new("A1FREQ", DataType::Float32, false),
        Field::new("INFO", DataType::Float32, true),
        Field::new("N", DataType::Int32, false),
        Field::new("BETA", statistic_data_type.clone(), false),
        Field::new("SE", statistic_data_type.clone(), false),
        Field::new("CHISQ", statistic_data_type.clone(), false),
        Field::new("LOG10P", statistic_data_type, false),
        Field::new("CORRECTION_METHOD", DataType::Utf8, false),
        Field::new("CORRECTION_STATUS", DataType::Utf8, false),
    ])
}

fn build_regenie_step2_parquet_record_batch_schema(chunk_schema: &Schema) -> Schema {
    let fields = chunk_schema
        .fields()
        .iter()
        .map(|field| {
            let data_type = match field.name().as_str() {
                "CORRECTION_METHOD" | "CORRECTION_STATUS" => {
                    DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Utf8))
                }
                _ => field.data_type().clone(),
            };
            Field::new(field.name().clone(), data_type, field.is_nullable()).with_metadata(field.metadata().clone())
        })
        .collect::<Vec<_>>();
    Schema::new_with_metadata(fields, chunk_schema.metadata().clone())
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::DataType;

    use super::{OutputMode, OutputSchema};

    #[test]
    fn result_schema_has_stable_columns_and_nullable_info() {
        for (mode, statistic_type) in [
            (OutputMode::BinaryScore, DataType::Float32),
            (OutputMode::BinaryFirth, DataType::Float64),
            (OutputMode::Linear, DataType::Float64),
        ] {
            let schema = OutputSchema::for_mode(mode);
            let expected_columns = [
                ("CHROM", DataType::Utf8, false),
                ("GENPOS", DataType::Int64, false),
                ("ID", DataType::Utf8, false),
                ("ALLELE0", DataType::Utf8, false),
                ("ALLELE1", DataType::Utf8, false),
                ("A1FREQ", DataType::Float32, false),
                ("INFO", DataType::Float32, true),
                ("N", DataType::Int32, false),
                ("BETA", statistic_type.clone(), false),
                ("SE", statistic_type.clone(), false),
                ("CHISQ", statistic_type.clone(), false),
                ("LOG10P", statistic_type.clone(), false),
                ("CORRECTION_METHOD", DataType::Utf8, false),
                ("CORRECTION_STATUS", DataType::Utf8, false),
            ];

            assert_eq!(schema.chunk.fields().len(), expected_columns.len());
            for (field, (name, data_type, nullable)) in schema.chunk.fields().iter().zip(expected_columns) {
                assert_eq!(field.name(), name);
                assert_eq!(field.data_type(), &data_type);
                assert_eq!(field.is_nullable(), nullable);
            }
        }
    }

    #[test]
    fn parquet_staging_uses_uint8_dictionaries_only_for_correction_labels() {
        for mode in [OutputMode::Linear, OutputMode::BinaryScore, OutputMode::BinaryFirth] {
            let schema = OutputSchema::for_mode(mode);
            for (public_field, staging_field) in schema.chunk.fields().iter().zip(schema.parquet_record_batch.fields())
            {
                let expected_data_type = match public_field.name().as_str() {
                    "CORRECTION_METHOD" | "CORRECTION_STATUS" => {
                        DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Utf8))
                    }
                    _ => public_field.data_type().clone(),
                };
                assert_eq!(staging_field.name(), public_field.name());
                assert_eq!(staging_field.data_type(), &expected_data_type);
                assert_eq!(staging_field.is_nullable(), public_field.is_nullable());
            }
        }
    }
}
