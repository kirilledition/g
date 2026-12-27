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

pub(super) struct OutputWriterConfig {
    pub(super) run_directory: PathBuf,
    pub(super) parts_directory: PathBuf,
    pub(super) collect_stage_timings: bool,
    pub(super) output_mode: crate::schema::OutputMode,
    pub(super) info_filter_plan_hash: Option<String>,
    stream_parts: bool,
}

pub struct OutputWriterSession {
    pending_chunks: Mutex<Option<PendingPart>>,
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

    fn new_with_writer_pool(config: OutputWriterConfig, writer_pool: Arc<OutputWriterPool>) -> Self {
        let worker_error = Arc::new(Mutex::new(None));
        let worker_commits = Arc::new(Mutex::new(Vec::new()));
        let stage_timings = Arc::new(Mutex::new(OutputStageTimingAccumulator::default()));
        let completion_tracker = OutputWriteCompletionTracker::new();
        Self {
            pending_chunks: Mutex::new(Some(PendingPart::new())),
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

    fn finish(&self, terminal_state: manifest::TerminalRunState<'_>) -> Result<(), OutputError> {
        let finish_start_time = start_optional_timing(self.config.collect_stage_timings);
        let flush_result = self.close_and_flush_pending_chunks();
        self.completion_tracker.wait()?;
        // A worker error can disconnect the stream before the coordinator seals it.
        self.raise_if_worker_failed()?;
        flush_result?;
        let manifest_commit_start_time = start_optional_timing(self.config.collect_stage_timings);
        manifest::finalize_run_manifest(&self.config.run_directory, self.take_worker_commits()?, terminal_state)?;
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
            pending.push(job)?;
            let batch = if pending.is_full() {
                std::mem::replace(pending, PendingPart::new()).seal()?
            } else if self.config.stream_parts {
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
            Ok(mut pending) => Ok(pending.take()),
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
/// Returns an error when the directory vector lengths differ, writer settings
/// are invalid, or a writer pool cannot be created.
pub(crate) fn create_output_writer_sessions(
    run_directories: Vec<PathBuf>,
    parts_directories: Vec<PathBuf>,
    writer_thread_count: u32,
    output_mode: crate::schema::OutputMode,
    info_filter_plan_hashes: Vec<Option<String>>,
    collect_stage_timings: bool,
) -> Result<Vec<OutputWriterSession>, OutputError> {
    if run_directories.len() != parts_directories.len() {
        return Err(OutputError::InvalidInput(format!(
            "Output writer run directory count ({}) does not match parts directory count ({}).",
            run_directories.len(),
            parts_directories.len()
        )));
    }
    if run_directories.len() != info_filter_plan_hashes.len() {
        return Err(OutputError::InvalidInput(
            "Each output writer needs a matching INFO filter configuration.".to_string(),
        ));
    }
    validate_output_writer_settings(writer_thread_count, run_directories.len())?;
    if run_directories.is_empty() {
        return Ok(Vec::new());
    }
    let writer_thread_count = usize::try_from(writer_thread_count).map_err(OutputError::runtime)?;
    let writer_pool = OutputWriterPool::new(writer_thread_count, crate::WRITER_QUEUE_DEPTH)?;
    // Never let a pool shared across phenotypes wait for another chunk.
    // A producer blocked on a full queue could otherwise starve every worker.
    let stream_parts = run_directories.len() == 1;
    Ok(run_directories
        .into_iter()
        .zip(parts_directories)
        .zip(info_filter_plan_hashes)
        .map(|((run_directory, parts_directory), info_filter_plan_hash)| {
            let config = OutputWriterConfig {
                run_directory,
                parts_directory,
                collect_stage_timings,
                output_mode,
                info_filter_plan_hash,
                stream_parts,
            };
            OutputWriterSession::new_with_writer_pool(config, Arc::clone(&writer_pool))
        })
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
    terminal_state: manifest::TerminalRunState<'_>,
) -> Result<(), OutputError> {
    if thread_count <= 1 {
        for writer_session in writer_sessions {
            writer_session.finish(terminal_state)?;
        }
        return Ok(());
    }
    let panic_message = match terminal_state {
        manifest::TerminalRunState::Completed => "Output writer finish thread panicked.",
        manifest::TerminalRunState::Interrupted { .. } => "Interrupted output writer finish thread panicked.",
    };
    for writer_session_batch in writer_sessions.chunks(thread_count) {
        std::thread::scope(|scope| -> Result<(), OutputError> {
            let writer_handles = writer_session_batch
                .iter()
                .map(|writer_session| scope.spawn(move || writer_session.finish(terminal_state)))
                .collect::<Vec<_>>();
            for writer_handle in writer_handles {
                writer_handle.join().map_err(|_| OutputError::Runtime(panic_message.to_string()))??;
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{create_output_writer_sessions, finish_output_writer_sessions};
    use crate::manifest::TerminalRunState;

    #[test]
    fn session_creation_validates_directory_geometry_and_writer_count() {
        let mismatch = create_output_writer_sessions(
            vec![PathBuf::from("run")],
            Vec::new(),
            1,
            crate::schema::OutputMode::BinaryScore,
            vec![None],
            false,
        )
        .err()
        .expect("directory count mismatch is rejected");
        assert!(mismatch.to_string().contains("run directory count (1)"));

        let empty = create_output_writer_sessions(
            Vec::new(),
            Vec::new(),
            0,
            crate::schema::OutputMode::BinaryScore,
            Vec::new(),
            false,
        )
        .expect("empty session set needs no workers");
        assert!(empty.is_empty());

        let zero_workers = create_output_writer_sessions(
            vec![PathBuf::from("run")],
            vec![PathBuf::from("parts")],
            0,
            crate::schema::OutputMode::BinaryScore,
            vec![None],
            false,
        )
        .err()
        .expect("nonempty session set needs workers");
        assert!(zero_workers.to_string().contains("Writer thread count must be at least 1"));
    }

    #[test]
    fn empty_session_completion_is_valid_for_serial_and_parallel_paths() {
        for thread_count in [0, 1, 2] {
            finish_output_writer_sessions(&[], thread_count, TerminalRunState::Completed)
                .expect("empty finish succeeds");
            finish_output_writer_sessions(&[], thread_count, TerminalRunState::Interrupted { signal_name: "SIGTERM" })
                .expect("empty interrupted finish succeeds");
        }
    }
}
