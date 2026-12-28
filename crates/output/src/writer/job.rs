use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::error::{OutputError, OutputResult};
use crate::schema;
use crate::timing::start_optional_timing;

use super::streams;
use super::types::{RegenieStep2ChunkWriteBatch, RegenieStep2ChunkWriteResult, RegenieStep2ChunkWriteTiming};

pub(crate) fn write_regenie_step2_chunk_job(
    parts_directory: &Path,
    job: RegenieStep2ChunkWriteBatch,
    output_mode: schema::OutputMode,
    info_filter_plan_hash: Option<&str>,
    execution_plan_hash: &str,
    collect_stage_timings: bool,
) -> OutputResult<Option<RegenieStep2ChunkWriteResult>> {
    write_chunk_job_with_writer(
        parts_directory,
        job,
        schema::OutputSchema::for_mode(output_mode),
        info_filter_plan_hash,
        execution_plan_hash,
        collect_stage_timings,
        std::convert::identity,
    )
}

pub(crate) fn write_chunk_job_with_writer<Writer: Write + Send>(
    parts_directory: &Path,
    job: RegenieStep2ChunkWriteBatch,
    output_schema: &schema::OutputSchema,
    info_filter_plan_hash: Option<&str>,
    execution_plan_hash: &str,
    collect_stage_timings: bool,
    wrap_file: impl FnOnce(File) -> Writer,
) -> OutputResult<Option<RegenieStep2ChunkWriteResult>> {
    let total_start_time = start_optional_timing(collect_stage_timings);
    // Arrow dataset discovery skips hidden files, including incomplete writes
    // left behind when a process stops before the atomic rename.
    let temporary_chunk_file_path = parts_directory.join(format!(".{}.tmp", job.chunk_file_name));
    let Some(stream_write_result) = streams::write_regenie_step2_chunks_to_parquet_file(
        job,
        output_schema,
        &temporary_chunk_file_path,
        info_filter_plan_hash,
        execution_plan_hash,
        collect_stage_timings,
        wrap_file,
    )?
    else {
        return Ok(None);
    };
    let chunk_commits = stream_write_result.chunk_commits;
    let first_commit = chunk_commits.first().ok_or_else(|| OutputError::Runtime("Empty Parquet part.".to_string()))?;
    let chunk_file_path = parts_directory.join(&first_commit.chunk_file_name);
    let (chunk_count, row_count) = if collect_stage_timings {
        let chunk_count = u64::try_from(chunk_commits.len()).map_err(OutputError::runtime)?;
        let row_count = chunk_commits.iter().try_fold(0_u64, |total, commit| {
            total.checked_add(u64::try_from(commit.row_count).map_err(OutputError::runtime)?).ok_or_else(|| {
                OutputError::Runtime("Rust output writer aggregate row count overflowed uint64.".to_string())
            })
        })?;
        (chunk_count, row_count)
    } else {
        (0, 0)
    };
    let record_batch_build_timing = stream_write_result.record_batch_build_timing;
    let record_batch_build_seconds = stream_write_result.record_batch_build_seconds;
    let parquet_file_write_timing = stream_write_result.parquet_file_write_timing;
    let parquet_file_rename_start_time = start_optional_timing(collect_stage_timings);
    std::fs::rename(&temporary_chunk_file_path, &chunk_file_path).map_err(OutputError::runtime)?;
    let parquet_file_rename_seconds =
        parquet_file_rename_start_time.map_or(0.0, |start_time| start_time.elapsed().as_secs_f64());
    let parquet_file_bytes = if collect_stage_timings {
        std::fs::metadata(&chunk_file_path).map_err(OutputError::runtime)?.len()
    } else {
        0
    };
    let parquet_file_write_seconds = parquet_file_write_timing.total_seconds();

    Ok(Some(RegenieStep2ChunkWriteResult {
        chunk_commits,
        timing: RegenieStep2ChunkWriteTiming {
            chunk_file_count: 1,
            chunk_count,
            row_count,
            record_batch_build_seconds,
            metadata_array_build_seconds: record_batch_build_timing.metadata_array_build_seconds,
            statistic_array_build_seconds: record_batch_build_timing.statistic_array_build_seconds,
            result_array_build_seconds: record_batch_build_timing.result_array_build_seconds,
            record_batch_try_new_seconds: record_batch_build_timing.record_batch_try_new_seconds,
            parquet_file_write_seconds,
            parquet_file_create_seconds: parquet_file_write_timing.file_create,
            parquet_writer_init_seconds: parquet_file_write_timing.writer_init,
            parquet_batch_write_seconds: parquet_file_write_timing.batch_write,
            parquet_writer_finish_seconds: parquet_file_write_timing.writer_finish,
            parquet_file_rename_seconds,
            arrow_array_memory_bytes: record_batch_build_timing.arrow_array_memory_bytes,
            parquet_file_bytes,
            total_seconds: total_start_time
                .map_or(0.0, |start_time| start_time.elapsed().as_secs_f64() - stream_write_result.receive_seconds),
        },
    }))
}
