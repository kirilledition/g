use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;

use super::types::PartMessage;
use crate::error::OutputError;
use crate::schema;
use crate::timing::start_optional_timing;

use super::chunk_manifest;
use super::record_batch::{RegenieStep2RecordBatchArrayCache, build_regenie_step2_record_batch};
use super::{
    OutputResult, REGENIE_STEP2_PARQUET_FLOAT_ENCODING, REGENIE_STEP2_PARQUET_MAX_ROW_GROUP_SIZE,
    REGENIE_STEP2_PARQUET_WRITE_BATCH_SIZE, REGENIE_STEP2_PARQUET_WRITER_VERSION, RegenieStep2ChunkStreamWriteResult,
    RegenieStep2ChunkWriteBatch, RegenieStep2ParquetFileWriteTiming, RegenieStep2RecordBatchBuildTiming,
};

pub(super) fn write_regenie_step2_chunks_to_parquet_file<Writer: Write + Send>(
    batch: RegenieStep2ChunkWriteBatch,
    output_schema: &schema::OutputSchema,
    chunk_file_path: &Path,
    info_filter_plan_hash: Option<&str>,
    execution_plan_hash: &str,
    collect_stage_timings: bool,
    wrap_file: impl FnOnce(File) -> Writer,
) -> OutputResult<Option<RegenieStep2ChunkStreamWriteResult>> {
    let file_create_start_time = start_optional_timing(collect_stage_timings);
    let output_file = File::create_new(chunk_file_path).map_err(|error| {
        OutputError::Runtime(format!("Cannot create Parquet staging file '{}': {error}", chunk_file_path.display()))
    })?;
    let file_create = file_create_start_time.map_or(0.0, |start_time| start_time.elapsed().as_secs_f64());

    let writer_init_start_time = start_optional_timing(collect_stage_timings);
    let writer_properties = build_regenie_step2_parquet_writer_properties();
    let mut writer =
        ArrowWriter::try_new(wrap_file(output_file), Arc::clone(&output_schema.chunk), Some(writer_properties))
            .map_err(OutputError::runtime)?;
    let writer_init = writer_init_start_time.map_or(0.0, |start_time| start_time.elapsed().as_secs_f64());

    let mut record_batch_build_timing = RegenieStep2RecordBatchBuildTiming::default();
    let mut record_batch_build_seconds = 0.0;
    let mut array_cache = RegenieStep2RecordBatchArrayCache::default();
    let mut batch_write = 0.0;
    let mut chunks = batch.chunks.into_iter();
    let mut receive_seconds = 0.0;
    let chunk_commits = loop {
        let receive_start_time = start_optional_timing(collect_stage_timings);
        let message = chunks.next();
        receive_seconds += receive_start_time.map_or(0.0, |start_time| start_time.elapsed().as_secs_f64());
        let chunk_job = match message {
            Some(PartMessage::Chunk(chunk)) => chunk,
            Some(PartMessage::Seal(commits)) => break commits,
            None => {
                drop(writer);
                std::fs::remove_file(chunk_file_path).map_err(OutputError::runtime)?;
                return Ok(None);
            }
        };
        let record_batch_build_start_time = start_optional_timing(collect_stage_timings);
        let record_batch_build_result = build_regenie_step2_record_batch(
            chunk_job,
            Arc::clone(&output_schema.parquet_record_batch),
            &mut array_cache,
            collect_stage_timings,
        )?;
        record_batch_build_seconds +=
            record_batch_build_start_time.map_or(0.0, |start_time| start_time.elapsed().as_secs_f64());
        record_batch_build_timing.add(record_batch_build_result.timing);

        let batch_write_start_time = start_optional_timing(collect_stage_timings);
        writer.write(&record_batch_build_result.record_batch).map_err(OutputError::runtime)?;
        batch_write += batch_write_start_time.map_or(0.0, |start_time| start_time.elapsed().as_secs_f64());
    };
    let writer_finish_start_time = start_optional_timing(collect_stage_timings);
    writer.append_key_value_metadata(KeyValue {
        key: schema::CHUNK_COMMITS_METADATA_KEY.to_string(),
        value: Some(chunk_manifest::build_chunk_commit_metadata_text(&chunk_commits)?),
    });
    writer.append_key_value_metadata(KeyValue {
        key: schema::EXECUTION_PLAN_HASH_METADATA_KEY.to_string(),
        value: Some(execution_plan_hash.to_string()),
    });
    if let Some(hash) = info_filter_plan_hash {
        writer.append_key_value_metadata(KeyValue {
            key: schema::INFO_FILTER_PLAN_HASH_METADATA_KEY.to_string(),
            value: Some(hash.to_string()),
        });
    }
    writer.close().map_err(OutputError::runtime)?;
    let writer_finish = writer_finish_start_time.map_or(0.0, |start_time| start_time.elapsed().as_secs_f64());
    Ok(Some(RegenieStep2ChunkStreamWriteResult {
        chunk_commits,
        receive_seconds,
        record_batch_build_timing,
        record_batch_build_seconds,
        parquet_file_write_timing: RegenieStep2ParquetFileWriteTiming {
            file_create,
            writer_init,
            batch_write,
            writer_finish,
        },
    }))
}

fn build_regenie_step2_parquet_writer_properties() -> WriterProperties {
    let compression = Compression::ZSTD(ZstdLevel::default());
    let mut properties = WriterProperties::builder()
        .set_writer_version(REGENIE_STEP2_PARQUET_WRITER_VERSION)
        .set_compression(compression)
        .set_write_batch_size(REGENIE_STEP2_PARQUET_WRITE_BATCH_SIZE)
        .set_max_row_group_row_count(Some(REGENIE_STEP2_PARQUET_MAX_ROW_GROUP_SIZE))
        .set_dictionary_enabled(false)
        .set_column_dictionary_enabled(ColumnPath::from("CHROM"), true)
        .set_column_dictionary_enabled(ColumnPath::from("ALLELE0"), true)
        .set_column_dictionary_enabled(ColumnPath::from("ALLELE1"), true)
        .set_column_dictionary_enabled(ColumnPath::from("N"), true)
        .set_column_dictionary_enabled(ColumnPath::from("CORRECTION_METHOD"), true)
        .set_column_dictionary_enabled(ColumnPath::from("CORRECTION_STATUS"), true);
    for column_name in ["A1FREQ", "INFO", "BETA", "SE", "CHISQ", "LOG10P"] {
        properties =
            properties.set_column_encoding(ColumnPath::from(column_name), REGENIE_STEP2_PARQUET_FLOAT_ENCODING);
    }
    properties.build()
}
