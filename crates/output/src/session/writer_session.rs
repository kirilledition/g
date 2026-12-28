use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use arrow::array::ArrayRef;

use crate::chunk::NativeChunkHandle;
use crate::error::OutputError;
use crate::manifest;
use crate::timing::{OutputStageTimingAccumulator, start_optional_timing, write_stage_timing_snapshot};
use crate::writer::{PendingPart, RegenieStep2ChunkJob, RegenieStep2ChunkWriteBatch};

use super::worker_pool::{OutputWriteCompletionTracker, OutputWriterPool};

pub(crate) struct OutputWriterConfig {
    pub(crate) run_directory: PathBuf,
    pub(crate) parts_directory: PathBuf,
    pub(crate) execution_plan_hash: String,
    pub(crate) planned_chunk_stops_by_start: Arc<BTreeMap<usize, usize>>,
    pub(crate) resumed_chunk_identifiers: Arc<BTreeSet<usize>>,
    pub(crate) collect_stage_timings: bool,
    pub(crate) output_mode: crate::schema::OutputMode,
    pub(crate) info_filter_plan_hash: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum WriterFinishError {
    #[error(transparent)]
    Output(#[from] OutputError),
    #[error("Output timing failed: {0}")]
    Timing(OutputError),
}

struct PendingOutput {
    part: PendingPart,
    submitted_chunk_identifiers: BTreeSet<usize>,
}

pub struct OutputWriterSession {
    pending_chunks: Mutex<Option<PendingOutput>>,
    stream_parts: bool,
    writer_pool: Arc<OutputWriterPool>,
    worker_error: Arc<Mutex<Option<String>>>,
    worker_commits: Arc<Mutex<Vec<manifest::RunManifestChunkCommit>>>,
    stage_timings: Arc<Mutex<OutputStageTimingAccumulator>>,
    completion_tracker: OutputWriteCompletionTracker,
    config: Arc<OutputWriterConfig>,
}

impl OutputWriterSession {
    pub(crate) fn filters_info(&self) -> bool {
        self.config.info_filter_plan_hash.is_some()
    }

    pub(crate) fn output_mode(&self) -> crate::schema::OutputMode {
        self.config.output_mode
    }

    fn new_with_writer_pool(
        config: OutputWriterConfig,
        writer_pool: Arc<OutputWriterPool>,
        stream_parts: bool,
    ) -> Self {
        let worker_error = Arc::new(Mutex::new(None));
        let worker_commits = Arc::new(Mutex::new(Vec::new()));
        let stage_timings = Arc::new(Mutex::new(OutputStageTimingAccumulator::default()));
        let completion_tracker = OutputWriteCompletionTracker::new();
        Self {
            pending_chunks: Mutex::new(Some(PendingOutput {
                part: PendingPart::new(),
                submitted_chunk_identifiers: BTreeSet::new(),
            })),
            stream_parts,
            writer_pool,
            worker_error,
            worker_commits,
            stage_timings,
            completion_tracker,
            config: Arc::new(config),
        }
    }

    pub(crate) fn abort(&self) -> Result<(), OutputError> {
        let close_result = self.close_pending_part().map(drop);
        self.completion_tracker.wait()?;
        self.raise_if_worker_failed()?;
        close_result
    }

    fn take_worker_commits(&self) -> Result<Vec<manifest::RunManifestChunkCommit>, OutputError> {
        let mut worker_commits = self
            .worker_commits
            .lock()
            .map_err(|_| OutputError::Runtime("Rust output writer commit lock was poisoned.".to_string()))?;
        Ok(std::mem::take(&mut *worker_commits))
    }

    fn finish(&self, signal_name: Option<&str>) -> Result<(), WriterFinishError> {
        let finish_start_time = start_optional_timing(self.config.collect_stage_timings);
        let flush_result = self.close_and_flush_pending_chunks();
        self.completion_tracker.wait()?;
        // A worker error can disconnect the stream before the coordinator seals it.
        self.raise_if_worker_failed()?;
        flush_result?;
        let manifest_commit_start_time = start_optional_timing(self.config.collect_stage_timings);
        let terminal_state = match signal_name {
            Some(signal_name) => manifest::TerminalRunState::Interrupted { signal_name },
            None => manifest::TerminalRunState::Completed {
                planned_chunk_stops_by_start: &self.config.planned_chunk_stops_by_start,
                info_filter_enabled: self.filters_info(),
            },
        };
        manifest::finalize_run_manifest(&self.config.run_directory, self.take_worker_commits()?, terminal_state)?;
        self.finish_timing(manifest_commit_start_time, finish_start_time).map_err(WriterFinishError::Timing)
    }

    fn finish_timing(
        &self,
        manifest_commit_start_time: Option<Instant>,
        finish_start_time: Option<Instant>,
    ) -> Result<(), OutputError> {
        if let Some(start_time) = manifest_commit_start_time {
            self.record_stage_timing(|stage_timings| {
                stage_timings.manifest_commit_seconds += start_time.elapsed().as_secs_f64();
                stage_timings.manifest_commit_count = stage_timings.manifest_commit_count.saturating_add(1);
            })?;
        }
        self.record_finish_timing(finish_start_time)?;
        self.write_stage_timing_snapshot()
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
            let mut guard = self
                .pending_chunks
                .lock()
                .map_err(|_| OutputError::Runtime("Rust output writer pending chunk lock was poisoned.".to_string()))?;
            let pending = guard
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
                || !pending.submitted_chunk_identifiers.insert(start)
            {
                return Err(OutputError::InvalidInput(format!("Output chunk {start} was already submitted.")));
            }
            let pending = &mut pending.part;
            pending.push(job)?;
            let batch = if pending.is_full() {
                std::mem::replace(pending, PendingPart::new()).seal()?
            } else if self.stream_parts {
                pending.take_batch()
            } else {
                None
            };
            if let Some(batch) = batch {
                self.enqueue_write_batch(batch)?;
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
        let pending = self.close_pending_part()?;
        if let Some(pending) = pending
            && let Some(batch) = pending.seal()?
        {
            self.enqueue_write_batch(batch)?;
        }
        Ok(())
    }

    fn close_pending_part(&self) -> Result<Option<PendingPart>, OutputError> {
        match self.pending_chunks.lock() {
            Ok(mut pending) => Ok(pending.take().map(|pending| pending.part)),
            Err(poisoned) => {
                // Drop the sender even on panic so no worker can wait for a seal.
                poisoned.into_inner().take();
                Err(OutputError::Runtime("Rust output writer pending chunk lock was poisoned.".to_string()))
            }
        }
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

pub(crate) fn validate_output_writer_settings(
    writer_thread_count: u32,
    output_run_count: usize,
) -> Result<(), OutputError> {
    if output_run_count == 0 {
        return Ok(());
    }
    let writer_thread_count = usize::try_from(writer_thread_count).map_err(OutputError::runtime)?;
    OutputWriterPool::validate_settings(writer_thread_count, crate::WRITER_QUEUE_DEPTH)
}

/// Create one native output writer session per run/parts directory pair.
///
/// # Errors
///
/// Returns an error when writer settings are invalid or a writer pool cannot be created.
pub(crate) fn create_output_writer_sessions(
    writer_configs: Vec<OutputWriterConfig>,
    writer_thread_count: u32,
) -> Result<Vec<OutputWriterSession>, OutputError> {
    validate_output_writer_settings(writer_thread_count, writer_configs.len())?;
    if writer_configs.is_empty() {
        return Ok(Vec::new());
    }
    let writer_thread_count = usize::try_from(writer_thread_count).map_err(OutputError::runtime)?;
    let writer_pool = OutputWriterPool::new(writer_thread_count, crate::WRITER_QUEUE_DEPTH)?;
    // Never let a pool shared across phenotypes wait for another chunk.
    // A producer blocked on a full queue could otherwise starve every worker.
    let stream_parts = writer_configs.len() == 1;
    Ok(writer_configs
        .into_iter()
        .map(|config| OutputWriterSession::new_with_writer_pool(config, Arc::clone(&writer_pool), stream_parts))
        .collect())
}

/// Finish output writer sessions, optionally in bounded parallel batches.
///
/// # Errors
///
/// Returns an error when a session cannot be closed, a writer task failed, a
/// manifest commit fails or a finish thread panics.
pub(crate) fn finish_output_writer_sessions(
    writer_sessions: &[Arc<OutputWriterSession>],
    thread_count: usize,
    signal_name: Option<&str>,
) -> Result<(), WriterFinishError> {
    // Every phenotype may own a buffered tail. Finish all sessions in plan
    // order, retaining the first data/manifest error ahead of timing errors.
    let mut first_failure = None;
    let mut record = |result: Result<(), WriterFinishError>| {
        if let Err(error) = result
            && (first_failure.is_none()
                || matches!(
                    (&first_failure, &error),
                    (Some(WriterFinishError::Timing(_)), WriterFinishError::Output(_))
                ))
        {
            first_failure = Some(error);
        }
    };
    if thread_count <= 1 {
        for writer_session in writer_sessions {
            record(writer_session.finish(signal_name));
        }
    } else {
        for writer_session_batch in writer_sessions.chunks(thread_count) {
            std::thread::scope(|scope| {
                let writer_handles = writer_session_batch
                    .iter()
                    .map(|writer_session| scope.spawn(move || writer_session.finish(signal_name)))
                    .collect::<Vec<_>>();
                for writer_handle in writer_handles {
                    record(writer_handle.join().unwrap_or_else(|_| {
                        Err(OutputError::Runtime("Output writer finish thread panicked.".to_string()).into())
                    }));
                }
            });
        }
    }
    first_failure.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::{create_output_writer_sessions, finish_output_writer_sessions, validate_output_writer_settings};

    #[test]
    fn session_creation_validates_writer_count() {
        let empty = create_output_writer_sessions(Vec::new(), 0).expect("empty session set needs no workers");
        assert!(empty.is_empty());

        let zero_workers = validate_output_writer_settings(0, 1).expect_err("nonempty session set needs workers");
        assert!(zero_workers.to_string().contains("Writer thread count must be at least 1"));
    }

    #[test]
    fn empty_session_completion_is_valid_for_serial_and_parallel_paths() {
        for thread_count in [0, 1, 2] {
            finish_output_writer_sessions(&[], thread_count, None).expect("empty finish succeeds");
            finish_output_writer_sessions(&[], thread_count, Some("SIGTERM"))
                .expect("empty interrupted finish succeeds");
        }
    }
}
