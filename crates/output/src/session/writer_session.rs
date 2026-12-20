use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use arrow::array::ArrayRef;

use crate::chunk::NativeChunkHandle;
use crate::error::OutputError;
use crate::manifest;
use crate::timing::{OutputStageTimingAccumulator, start_optional_timing, write_stage_timing_snapshot};
use crate::writer::{RegenieStep2ChunkJob, RegenieStep2ChunkWriteBatch, build_part_file_name};

use super::worker_pool::{OutputWriteCompletionTracker, OutputWriterPool};

pub(crate) struct OutputWriterConfig {
    pub(crate) schemas: &'static crate::schema::ResultSchemas,
    pub(crate) run_directory: PathBuf,
    pub(crate) parts_directory: PathBuf,
    pub(crate) execution_plan_hash: String,
    pub(crate) planned_chunk_stops_by_start: Arc<BTreeMap<usize, usize>>,
    pub(crate) resumed_chunk_identifiers: Arc<BTreeSet<usize>>,
    pub(crate) collect_stage_timings: bool,
}

struct PendingOutput {
    chunks: Vec<RegenieStep2ChunkJob>,
    submitted_chunk_identifiers: BTreeSet<usize>,
}

pub struct OutputWriterSession {
    pending_chunks: Mutex<Option<PendingOutput>>,
    writer_pool: Arc<OutputWriterPool>,
    worker_error: Arc<Mutex<Option<String>>>,
    worker_commits: Arc<Mutex<Vec<manifest::RunManifestChunkCommit>>>,
    stage_timings: Arc<Mutex<OutputStageTimingAccumulator>>,
    completion_tracker: OutputWriteCompletionTracker,
    config: Arc<OutputWriterConfig>,
}

impl OutputWriterSession {
    fn new_with_writer_pool(config: OutputWriterConfig, writer_pool: Arc<OutputWriterPool>) -> Self {
        let worker_error = Arc::new(Mutex::new(None));
        let worker_commits = Arc::new(Mutex::new(Vec::new()));
        let stage_timings = Arc::new(Mutex::new(OutputStageTimingAccumulator::default()));
        let completion_tracker = OutputWriteCompletionTracker::new();
        Self {
            pending_chunks: Mutex::new(Some(PendingOutput {
                chunks: Vec::with_capacity(crate::CHUNKS_PER_PARQUET_FILE),
                submitted_chunk_identifiers: BTreeSet::new(),
            })),
            writer_pool,
            worker_error,
            worker_commits,
            stage_timings,
            completion_tracker,
            config: Arc::new(config),
        }
    }

    /// Persist a failed null fit before submitting any affected chromosome rows.
    ///
    /// # Errors
    ///
    /// Returns an error if the phenotype's manifest cannot be updated.
    pub fn record_null_model_failure(
        &self,
        model: g_plan::BinaryNullModel,
        chromosome: &str,
    ) -> Result<(), OutputError> {
        manifest::record_null_model_failure(&self.config.run_directory, model, chromosome)
    }

    pub(crate) fn finish(&self) -> Result<(), OutputError> {
        let finish_start_time = start_optional_timing(self.config.collect_stage_timings);
        self.flush_and_finalize(manifest::TerminalRunState::Completed {
            planned_chunk_stops_by_start: &self.config.planned_chunk_stops_by_start,
        })?;
        self.record_finish_timing(finish_start_time)?;
        self.write_stage_timing_snapshot()
    }

    pub(crate) fn finish_interrupted(&self, signal_name: &str) -> Result<(), OutputError> {
        let finish_start_time = start_optional_timing(self.config.collect_stage_timings);
        self.flush_and_finalize(manifest::TerminalRunState::Interrupted { signal_name })?;
        self.record_finish_timing(finish_start_time)?;
        self.write_stage_timing_snapshot()
    }

    pub(crate) fn abort(&self) -> Result<(), OutputError> {
        self.close_and_discard_pending_chunks()?;
        self.completion_tracker.wait()?;
        Ok(())
    }

    fn take_worker_commits(&self) -> Result<Vec<manifest::RunManifestChunkCommit>, OutputError> {
        let mut worker_commits = self
            .worker_commits
            .lock()
            .map_err(|_| OutputError::Runtime("Rust output writer commit lock was poisoned.".to_string()))?;
        Ok(std::mem::take(&mut *worker_commits))
    }

    fn flush_and_finalize(&self, terminal_state: manifest::TerminalRunState<'_>) -> Result<(), OutputError> {
        self.close_and_flush_pending_chunks()?;
        self.completion_tracker.wait()?;
        self.raise_if_worker_failed()?;
        let manifest_commit_start_time = start_optional_timing(self.config.collect_stage_timings);
        manifest::finalize_run_manifest(&self.config.run_directory, self.take_worker_commits()?, terminal_state)?;
        if let Some(start_time) = manifest_commit_start_time {
            self.record_stage_timing(|stage_timings| {
                stage_timings.manifest_commit_seconds += start_time.elapsed().as_secs_f64();
                stage_timings.manifest_commit_count = stage_timings.manifest_commit_count.saturating_add(1);
            })?;
        }
        Ok(())
    }

    pub(crate) fn write_regenie2_native_chunk_handle_arrays(
        &self,
        chunk_handle: NativeChunkHandle,
        beta: ArrayRef,
        standard_error: ArrayRef,
        chi_squared: ArrayRef,
        log10_p_value: ArrayRef,
        correction_code: Option<ArrayRef>,
    ) -> Result<(), OutputError> {
        let expected_type = &self.config.schemas.test_statistic_type;
        if chi_squared.data_type() != expected_type || log10_p_value.data_type() != expected_type {
            return Err(OutputError::InvalidInput(format!(
                "Expected {expected_type} CHISQ and LOG10P for this execution plan, got {} and {}.",
                chi_squared.data_type(),
                log10_p_value.data_type()
            )));
        }
        let job = RegenieStep2ChunkJob {
            chunk_handle,
            beta,
            se: standard_error,
            chisq: chi_squared,
            log10p: log10_p_value,
            correction_code,
        };
        self.raise_if_worker_failed()?;
        let enqueue_start_time = start_optional_timing(self.config.collect_stage_timings);
        {
            let mut pending_chunks_guard = self
                .pending_chunks
                .lock()
                .map_err(|_| OutputError::Runtime("Rust output writer pending chunk lock was poisoned.".to_string()))?;
            let pending_chunks = pending_chunks_guard
                .as_mut()
                .ok_or_else(|| OutputError::Runtime("Rust output writer session is already closed.".to_string()))?;
            let start = usize::try_from(job.chunk_handle.chunk_identifier)
                .map_err(|_| OutputError::InvalidInput("Output chunk identifier is out of bounds.".to_string()))?;
            let stop = usize::try_from(job.chunk_handle.variant_stop_index()?).map_err(OutputError::runtime)?;
            if self.config.planned_chunk_stops_by_start.get(&start) != Some(&stop) {
                return Err(OutputError::InvalidInput(format!(
                    "Output chunk {start}..{stop} does not match the planned chunk geometry."
                )));
            }
            if self.config.resumed_chunk_identifiers.contains(&start)
                || !pending_chunks.submitted_chunk_identifiers.insert(start)
            {
                return Err(OutputError::InvalidInput(format!("Output chunk {start} was already submitted.")));
            }
            pending_chunks.chunks.push(job);
            if pending_chunks.chunks.len() >= crate::CHUNKS_PER_PARQUET_FILE {
                let chunks =
                    std::mem::replace(&mut pending_chunks.chunks, Vec::with_capacity(crate::CHUNKS_PER_PARQUET_FILE));
                // Closing must wait until the writer pool registers this batch.
                self.enqueue_write_batch(build_chunk_write_batch(chunks))?;
            }
        }
        if let Some(start_time) = enqueue_start_time {
            self.record_stage_timing(|stage_timings| {
                stage_timings.enqueue_seconds += start_time.elapsed().as_secs_f64();
                stage_timings.enqueue_count = stage_timings.enqueue_count.saturating_add(1);
            })?;
        }
        Ok(())
    }

    fn close_and_flush_pending_chunks(&self) -> Result<(), OutputError> {
        let write_batch = {
            let mut pending_chunks_guard = self
                .pending_chunks
                .lock()
                .map_err(|_| OutputError::Runtime("Rust output writer pending chunk lock was poisoned.".to_string()))?;
            pending_chunks_guard.take().and_then(|pending_chunks| {
                (!pending_chunks.chunks.is_empty()).then(|| build_chunk_write_batch(pending_chunks.chunks))
            })
        };
        if let Some(write_batch) = write_batch {
            self.enqueue_write_batch(write_batch)?;
        }
        Ok(())
    }

    fn close_and_discard_pending_chunks(&self) -> Result<(), OutputError> {
        let mut pending_chunks_guard = self
            .pending_chunks
            .lock()
            .map_err(|_| OutputError::Runtime("Rust output writer pending chunk lock was poisoned.".to_string()))?;
        pending_chunks_guard.take();
        Ok(())
    }

    fn enqueue_write_batch(&self, write_batch: RegenieStep2ChunkWriteBatch) -> Result<(), OutputError> {
        let flush_start_time = start_optional_timing(self.config.collect_stage_timings);
        self.writer_pool.enqueue_regenie_step2(
            write_batch,
            &self.config,
            &self.worker_error,
            &self.worker_commits,
            &self.stage_timings,
            &self.completion_tracker,
        )?;
        if let Some(start_time) = flush_start_time {
            self.record_stage_timing(|stage_timings| {
                stage_timings.coordinator_flush_seconds += start_time.elapsed().as_secs_f64();
                stage_timings.coordinator_flush_count = stage_timings.coordinator_flush_count.saturating_add(1);
            })?;
        }
        Ok(())
    }

    fn record_finish_timing(&self, finish_start_time: Option<Instant>) -> Result<(), OutputError> {
        if let Some(start_time) = finish_start_time {
            self.record_stage_timing(|stage_timings| {
                stage_timings.finish_total_seconds += start_time.elapsed().as_secs_f64();
                stage_timings.finish_count = stage_timings.finish_count.saturating_add(1);
            })?;
        }
        Ok(())
    }

    fn record_stage_timing(
        &self,
        update_stage_timings: impl FnOnce(&mut OutputStageTimingAccumulator),
    ) -> Result<(), OutputError> {
        if !self.config.collect_stage_timings {
            return Ok(());
        }
        let mut stage_timings = self
            .stage_timings
            .lock()
            .map_err(|_| OutputError::Runtime("Rust output writer stage timing lock was poisoned.".to_string()))?;
        update_stage_timings(&mut stage_timings);
        Ok(())
    }

    fn write_stage_timing_snapshot(&self) -> Result<(), OutputError> {
        if !self.config.collect_stage_timings {
            return Ok(());
        }
        let stage_timings = self
            .stage_timings
            .lock()
            .map_err(|_| OutputError::Runtime("Rust output writer stage timing lock was poisoned.".to_string()))?;
        write_stage_timing_snapshot(&self.config.run_directory, &stage_timings)
    }

    fn raise_if_worker_failed(&self) -> Result<(), OutputError> {
        let worker_error = self
            .worker_error
            .lock()
            .map_err(|_| OutputError::Runtime("Rust output writer error lock was poisoned.".to_string()))?;
        if let Some(error) = worker_error.as_ref() {
            return Err(OutputError::Runtime(error.clone()));
        }
        Ok(())
    }
}

fn build_chunk_write_batch(chunks: Vec<RegenieStep2ChunkJob>) -> RegenieStep2ChunkWriteBatch {
    let first_chunk_identifier = chunks.first().map_or(0, |chunk_job| chunk_job.chunk_handle.chunk_identifier);
    let last_chunk_identifier =
        chunks.last().map_or(first_chunk_identifier, |chunk_job| chunk_job.chunk_handle.chunk_identifier);
    let chunk_file_name = build_part_file_name(first_chunk_identifier, last_chunk_identifier);
    RegenieStep2ChunkWriteBatch { chunk_file_name, chunks }
}

pub(crate) fn validate_output_writer_settings(
    output_plan: &g_plan::OutputPlan,
    output_run_count: usize,
) -> Result<(), OutputError> {
    if output_run_count == 0 {
        return Ok(());
    }
    let writer_thread_count = usize::try_from(output_plan.writer_thread_count).map_err(OutputError::runtime)?;
    OutputWriterPool::validate_settings(writer_thread_count, crate::WRITER_QUEUE_DEPTH)
}

/// Create one native output writer session per phenotype.
///
/// # Errors
///
/// Returns an error when writer settings are invalid or a pool cannot be created.
pub(crate) fn create_output_writer_sessions(
    configs: Vec<OutputWriterConfig>,
    output_plan: &g_plan::OutputPlan,
) -> Result<Vec<OutputWriterSession>, OutputError> {
    validate_output_writer_settings(output_plan, configs.len())?;
    if configs.is_empty() {
        return Ok(Vec::new());
    }
    let writer_thread_count = usize::try_from(output_plan.writer_thread_count).map_err(OutputError::runtime)?;
    let writer_pool = OutputWriterPool::new(writer_thread_count, crate::WRITER_QUEUE_DEPTH)?;
    Ok(configs
        .into_iter()
        .map(|config| OutputWriterSession::new_with_writer_pool(config, Arc::clone(&writer_pool)))
        .collect())
}

/// Finish output writer sessions, optionally in bounded parallel batches.
///
/// # Errors
///
/// Returns an error when a session cannot be closed, a writer task failed, a
/// manifest commit fails or a finish thread panics.
pub(crate) fn finish_output_writer_sessions(
    writer_sessions: &[&OutputWriterSession],
    thread_count: usize,
) -> Result<(), OutputError> {
    if thread_count <= 1 {
        for writer_session in writer_sessions {
            writer_session.finish()?;
        }
        return Ok(());
    }
    for writer_session_batch in writer_sessions.chunks(thread_count) {
        finish_output_writer_session_batch(writer_session_batch)?;
    }
    Ok(())
}

/// Flush interrupted output writer sessions and mark their manifests interrupted.
///
/// # Errors
///
/// Returns an error when a session cannot be closed, a writer task failed, a
/// manifest update fails, or an interrupted-finish thread panics.
pub(crate) fn finish_interrupted_output_writer_sessions(
    writer_sessions: &[&OutputWriterSession],
    thread_count: usize,
    signal_name: &str,
) -> Result<(), OutputError> {
    if thread_count <= 1 {
        for writer_session in writer_sessions {
            writer_session.finish_interrupted(signal_name)?;
        }
        return Ok(());
    }
    for writer_session_batch in writer_sessions.chunks(thread_count) {
        finish_interrupted_output_writer_session_batch(writer_session_batch, signal_name)?;
    }
    Ok(())
}

fn finish_output_writer_session_batch(writer_sessions: &[&OutputWriterSession]) -> Result<(), OutputError> {
    std::thread::scope(|scope| {
        let writer_handles = writer_sessions
            .iter()
            .map(|writer_session| scope.spawn(move || writer_session.finish()))
            .collect::<Vec<_>>();
        for writer_handle in writer_handles {
            writer_handle
                .join()
                .map_err(|_| OutputError::Runtime("Output writer finish thread panicked.".to_string()))??;
        }
        Ok(())
    })
}
fn finish_interrupted_output_writer_session_batch(
    writer_sessions: &[&OutputWriterSession],
    signal_name: &str,
) -> Result<(), OutputError> {
    std::thread::scope(|scope| {
        let writer_handles = writer_sessions
            .iter()
            .map(|writer_session| scope.spawn(move || writer_session.finish_interrupted(signal_name)))
            .collect::<Vec<_>>();
        for writer_handle in writer_handles {
            writer_handle
                .join()
                .map_err(|_| OutputError::Runtime("Interrupted output writer finish thread panicked.".to_string()))??;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::{
        OutputWriterSession, create_output_writer_sessions, finish_interrupted_output_writer_sessions,
        finish_output_writer_sessions, validate_output_writer_settings,
    };

    fn output_plan(writer_thread_count: u32) -> g_plan::OutputPlan {
        g_plan::OutputPlan { output_run_root: "unused".to_string(), resume: false, writer_thread_count }
    }

    #[test]
    fn session_creation_validates_writer_count() {
        let empty = create_output_writer_sessions(Vec::new(), &output_plan(0)).expect("empty set needs no workers");
        assert!(empty.is_empty());

        let zero_workers =
            validate_output_writer_settings(&output_plan(0), 1).expect_err("nonempty session set needs workers");
        assert!(zero_workers.to_string().contains("Writer thread count must be at least 1"));
    }

    #[test]
    fn empty_session_completion_is_valid_for_serial_and_parallel_paths() {
        let sessions: [&OutputWriterSession; 0] = [];
        finish_output_writer_sessions(&sessions, 1).expect("serial empty finish succeeds");
        finish_output_writer_sessions(&sessions, 2).expect("parallel empty finish succeeds");
        finish_interrupted_output_writer_sessions(&sessions, 1, "SIGTERM")
            .expect("serial empty interrupted finish succeeds");
        finish_interrupted_output_writer_sessions(&sessions, 2, "SIGTERM")
            .expect("parallel empty interrupted finish succeeds");
    }
}
