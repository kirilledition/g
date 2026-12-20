use std::sync::{Arc, LazyLock};

use arrow::datatypes::{DataType, Field, Schema};
use g_plan::AssociationMode;

pub(crate) const CHUNK_COMMITS_METADATA_KEY: &str = "g.output.chunk_commits";
pub(crate) const EXECUTION_PLAN_HASH_METADATA_KEY: &str = "g.output.execution_plan_hash";

/// The execution plan selects one immutable field contract for every part,
/// including recovered parts and the last, potentially partial, batch.
pub(crate) struct ResultSchemas {
    pub(crate) chunk: Arc<Schema>,
    pub(crate) parquet_record_batch: Arc<Schema>,
    pub(crate) test_statistic_type: DataType,
}

pub(crate) fn result_schemas(association_mode: AssociationMode) -> &'static ResultSchemas {
    static LINEAR: LazyLock<ResultSchemas> = LazyLock::new(|| build_result_schemas(DataType::Float64));
    static BINARY: LazyLock<ResultSchemas> = LazyLock::new(|| build_result_schemas(DataType::Float32));
    match association_mode {
        AssociationMode::Regenie2Linear => &LINEAR,
        AssociationMode::Regenie2Binary => &BINARY,
    }
}

fn build_result_schemas(test_statistic_type: DataType) -> ResultSchemas {
    let chunk = Arc::new(Schema::new(vec![
        Field::new("CHROM", DataType::Utf8, false),
        Field::new("GENPOS", DataType::Int64, false),
        Field::new("ID", DataType::Utf8, false),
        Field::new("ALLELE0", DataType::Utf8, false),
        Field::new("ALLELE1", DataType::Utf8, false),
        Field::new("A1FREQ", DataType::Float32, false),
        Field::new("INFO", DataType::Float32, true),
        Field::new("N", DataType::Int32, false),
        Field::new("BETA", DataType::Float32, false),
        Field::new("SE", DataType::Float32, false),
        Field::new("CHISQ", test_statistic_type.clone(), false),
        Field::new("LOG10P", test_statistic_type.clone(), false),
        Field::new("CORRECTION_METHOD", DataType::Utf8, false),
        Field::new("CORRECTION_STATUS", DataType::Utf8, false),
    ]));
    let parquet_record_batch = Arc::new(build_regenie_step2_parquet_record_batch_schema(&chunk));
    ResultSchemas { chunk, parquet_record_batch, test_statistic_type }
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
    use g_plan::AssociationMode;

    use super::result_schemas;

    #[test]
    fn result_schema_has_stable_columns_and_nullable_info() {
        for (mode, test_statistic_type) in
            [(AssociationMode::Regenie2Linear, DataType::Float64), (AssociationMode::Regenie2Binary, DataType::Float32)]
        {
            let expected_columns = [
                ("CHROM", DataType::Utf8, false),
                ("GENPOS", DataType::Int64, false),
                ("ID", DataType::Utf8, false),
                ("ALLELE0", DataType::Utf8, false),
                ("ALLELE1", DataType::Utf8, false),
                ("A1FREQ", DataType::Float32, false),
                ("INFO", DataType::Float32, true),
                ("N", DataType::Int32, false),
                ("BETA", DataType::Float32, false),
                ("SE", DataType::Float32, false),
                ("CHISQ", test_statistic_type.clone(), false),
                ("LOG10P", test_statistic_type, false),
                ("CORRECTION_METHOD", DataType::Utf8, false),
                ("CORRECTION_STATUS", DataType::Utf8, false),
            ];

            let fields = result_schemas(mode).chunk.fields();
            assert_eq!(fields.len(), expected_columns.len());
            for (field, (name, data_type, nullable)) in fields.iter().zip(expected_columns) {
                assert_eq!(field.name(), name);
                assert_eq!(field.data_type(), &data_type);
                assert_eq!(field.is_nullable(), nullable);
            }
        }
    }

    #[test]
    fn parquet_staging_uses_uint8_dictionaries_only_for_correction_labels() {
        for mode in [AssociationMode::Regenie2Linear, AssociationMode::Regenie2Binary] {
            let schemas = result_schemas(mode);
            assert_eq!(schemas.chunk.fields().len(), schemas.parquet_record_batch.fields().len());
            for (public_field, staging_field) in
                schemas.chunk.fields().iter().zip(schemas.parquet_record_batch.fields())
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
