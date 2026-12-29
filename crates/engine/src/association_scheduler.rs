//! Bounded two-stage association batch scheduler.

// The private scheduler is also included by path in the Criterion benchmark.
#[path = "association_scheduler/upload.rs"]
mod upload;

use std::any::Any;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

use crate::backend::{AssociationBackend, MaterializedAssociationBatch, MaterializedGenotypeStatistics};
use crossbeam_channel::{Receiver, RecvTimeoutError, SendTimeoutError, Sender, TryRecvError};
use g_genotype::{GenotypeBatch, GenotypeBatchPayload, OwnedGenotypeBuffer};
use g_genotype_contracts::ChunkOutputStatistics;
use g_output::{NativeChunkHandle, NativeVariantMetadataHandle};

use crate::output_schedule::ActiveTraitSelection;

const COMPUTE_WORKER_NAME: &str = "g-association-compute";
const MATERIALIZATION_WORKER_NAME: &str = "g-association-materialization";
const TRANSFERRED_BATCH_CAPACITY: usize = 1;
const DEVICE_RESULT_CAPACITY: usize = 2;
const TRANSFERRED_BATCH_QUEUE: &str = "transferred batch";
const DEVICE_RESULT_QUEUE: &str = "device result";
const COMPLETED_BATCH_QUEUE: &str = "completed batch";
const TRANSFER_STAGE: &str = "device transfer";
const COMPUTE_WORKER: &str = "compute";
const MATERIALIZATION_WORKER: &str = "materialization";
const CHANNEL_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// One owned association batch ready for device compute.
#[derive(Debug)]
pub(crate) struct ScheduledAssociationBatch {
    pub(crate) genotypes: GenotypeBatch,
    pub(crate) metadata: NativeVariantMetadataHandle,
    pub(crate) active_trait_selection: ActiveTraitSelection,
    pub(crate) posterior_info: Option<Vec<g_genotype::RegenieInfo>>,
}

impl ScheduledAssociationBatch {
    fn validate<BackendError>(&self) -> SchedulerResult<(), BackendError> {
        let genotypes = &self.genotypes;
        if self.metadata.row_count() != genotypes.logical_variant_count {
            return Err(SchedulerError::InvalidBatch {
                message: format!(
                    "metadata contains {} variants, genotype batch contains {}",
                    self.metadata.row_count(),
                    genotypes.logical_variant_count
                ),
            });
        }
        if let Some(info) = &self.posterior_info
            && info.len() != genotypes.logical_variant_count
        {
            return Err(SchedulerError::InvalidBatch {
                message: format!(
                    "posterior INFO contains {} variants, genotype batch contains {}",
                    info.len(),
                    genotypes.logical_variant_count
                ),
            });
        }
        if genotypes.compute_variant_count < genotypes.logical_variant_count {
            return Err(SchedulerError::InvalidBatch {
                message: format!(
                    "compute variant count {} is smaller than logical variant count {}",
                    genotypes.compute_variant_count, genotypes.logical_variant_count
                ),
            });
        }
        if let GenotypeBatchPayload::Decoded { genotypes: values, statistics } = &genotypes.payload {
            validate_decoded_batch::<BackendError>(genotypes, values, statistics)?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct AssociationBatchContext {
    pub(crate) variant_start_index: usize,
    pub(crate) metadata: NativeVariantMetadataHandle,
    pub(crate) active_trait_selection: ActiveTraitSelection,
    /// Only logical rows have posterior scores. They stay on the host and out of the backend cache.
    pub(crate) posterior_info: Option<Vec<g_genotype::RegenieInfo>>,
}

/// The worker validates device summaries before handing the result to the writer.
#[derive(Debug)]
pub(crate) enum CompletedGenotypeStatistics {
    Fresh { statistics: ChunkOutputStatistics, output_columns: Option<Arc<OnceLock<NativeChunkHandle>>> },
    Cached(NativeChunkHandle),
}

impl TryFrom<MaterializedGenotypeStatistics> for CompletedGenotypeStatistics {
    type Error = g_genotype::GenotypeError;

    fn try_from(source: MaterializedGenotypeStatistics) -> Result<Self, Self::Error> {
        match source {
            MaterializedGenotypeStatistics::Ready(statistics) => Ok(Self::Fresh { statistics, output_columns: None }),
            MaterializedGenotypeStatistics::Packed8Raw { statistics, output_columns } => {
                Ok(Self::Fresh { statistics: statistics.into_output_statistics()?, output_columns })
            }
            MaterializedGenotypeStatistics::Cached(columns) => Ok(Self::Cached(columns)),
        }
    }
}

/// One completed host result and the resources that produced it.
#[derive(Debug)]
pub(crate) struct CompletedAssociationBatch {
    pub(crate) context: AssociationBatchContext,
    pub(crate) statistics: CompletedGenotypeStatistics,
    pub(crate) result: g_output::Regenie2StatisticBatch,
}

#[derive(Debug)]
// Keeping completed batches inline avoids one allocation on every hot-path
// result; the small release event occurs only at drained transitions.
#[allow(clippy::large_enum_variant)]
enum AssociationSchedulerEvent {
    Completed(CompletedAssociationBatch),
    ChromosomeReleased,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum SchedulerError<BackendError> {
    #[error("invalid scheduled association batch: {message}")]
    InvalidBatch { message: String },
    #[error("association backend failed during {stage}: {source}")]
    Backend {
        stage: &'static str,
        #[source]
        source: BackendError,
    },
    #[error(transparent)]
    Genotype(#[from] g_genotype::GenotypeError),
    #[error("association scheduler {worker} worker could not start: {message}")]
    WorkerSpawn { worker: &'static str, message: String },
    #[error("association scheduler {worker} worker panicked: {message}")]
    WorkerPanicked { worker: &'static str, message: String },
    #[error("association scheduler {queue} channel disconnected unexpectedly")]
    ChannelDisconnected { queue: &'static str },
    #[error("association scheduler is closed")]
    Closed,
    #[error("association scheduler requires a prepared chromosome before batch submission")]
    ChromosomeNotPrepared,
    #[error("association scheduler already has a prepared chromosome")]
    ChromosomeAlreadyPrepared,
    #[error("association scheduler chromosome release is already pending")]
    ChromosomeReleasePending,
    #[error(
        "association scheduler cannot change chromosomes with batches pending: {submitted} submitted, {completed} completed"
    )]
    ChromosomeTransitionPending { submitted: usize, completed: usize },
    #[error("association scheduler has no submitted batch available to receive")]
    NoPendingBatch,
    #[error("association scheduler submitted-batch counter overflowed")]
    BatchCounterOverflow,
    #[error("association scheduler submission must be closed before joining workers")]
    SubmissionOpen,
    #[error(
        "association scheduler batches must be drained before joining workers: {submitted} submitted, {completed} completed"
    )]
    PendingBatches { submitted: usize, completed: usize },
    #[error("association scheduler was aborted")]
    Aborted,
}

type SchedulerResult<Value, BackendError> = Result<Value, SchedulerError<BackendError>>;

struct DeviceAssociationBatch<DeviceResult> {
    context: AssociationBatchContext,
    device_result: DeviceResult,
}

struct TransferredAssociationBatch<TransferredInput> {
    context: AssociationBatchContext,
    input: TransferredInput,
}

// Keeping batches inline lets the bounded channel allocate its storage once;
// boxing the hot variant would add one allocation to every submitted batch.
enum ComputeCommand<ChromosomeState, TransferredInput> {
    PrepareChromosome { state: ChromosomeState },
    ReleaseChromosome,
    ComputeBatch { batch: TransferredAssociationBatch<TransferredInput> },
    PendingUpload { context: AssociationBatchContext, ready: Receiver<TransferredInput> },
}

#[derive(Debug, Default)]
struct PipelineSchedulerState {
    submitted_batch_count: usize,
    completed_batch_count: usize,
    chromosome_prepared: bool,
    chromosome_release_pending: bool,
}

#[derive(Debug)]
struct SchedulerControl<BackendError> {
    aborted: std::sync::atomic::AtomicBool,
    first_error: Mutex<Option<SchedulerError<BackendError>>>,
}

impl<BackendError> SchedulerControl<BackendError> {
    const fn new() -> Self {
        Self { aborted: std::sync::atomic::AtomicBool::new(false), first_error: Mutex::new(None) }
    }

    fn abort(&self) {
        self.aborted.store(true, std::sync::atomic::Ordering::Release);
    }

    fn is_aborted(&self) -> bool {
        self.aborted.load(std::sync::atomic::Ordering::Acquire)
    }

    fn record_error(&self, error: SchedulerError<BackendError>) {
        let mut first_error = self.first_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Taking the original error must not allow a later cleanup panic to replace it.
        if !self.is_aborted() {
            *first_error = Some(error);
        }
        self.abort();
    }

    fn check_active(&self) -> SchedulerResult<(), BackendError> {
        // Acquire the abort flag before consuming the published worker error.
        // Successful submissions and polls never need the error mutex.
        if self.is_aborted() {
            return Err(self.take_error().unwrap_or(SchedulerError::Aborted));
        }
        Ok(())
    }

    fn take_error(&self) -> Option<SchedulerError<BackendError>> {
        self.first_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
    }
}

/// One bounded decoded-to-device-to-host delivery pipeline.
pub(crate) struct AssociationBatchPipeline<'group, Backend>
where
    Backend: AssociationBackend + 'static,
{
    backend: Arc<Backend>,
    group: &'group Backend::GroupState,
    compute_sender: Option<Sender<ComputeCommand<Backend::ChromosomeState, Backend::TransferredInput>>>,
    event_receiver: Receiver<AssociationSchedulerEvent>,
    upload_worker: Option<upload::Worker<Backend::TransferredInput>>,
    compute_worker: Option<thread::JoinHandle<()>>,
    materialization_worker: Option<thread::JoinHandle<()>>,
    #[cfg(test)]
    pub(crate) compute_shutdown_started: Receiver<()>,
    control: Arc<SchedulerControl<Backend::Error>>,
    state: PipelineSchedulerState,
}

impl<'group, Backend> AssociationBatchPipeline<'group, Backend>
where
    Backend: AssociationBackend + 'static,
{
    /// Start one two-stage pipeline with the engine's bounded capacities.
    ///
    /// # Errors
    ///
    /// Returns an error when a worker thread cannot be started.
    pub(crate) fn new(
        backend: Arc<Backend>,
        group: &'group Backend::GroupState,
    ) -> SchedulerResult<Self, Backend::Error> {
        let (compute_sender, compute_receiver) = crossbeam_channel::bounded(TRANSFERRED_BATCH_CAPACITY);
        let (device_sender, device_receiver) = crossbeam_channel::bounded(DEVICE_RESULT_CAPACITY);
        let (event_sender, event_receiver) = crossbeam_channel::bounded(DEVICE_RESULT_CAPACITY);
        let (materialization_finished, wait_for_materialization) = crossbeam_channel::bounded(1);
        #[cfg(test)]
        let (notify_compute_shutdown, compute_shutdown_started) = crossbeam_channel::bounded(1);
        let control = Arc::new(SchedulerControl::new());

        let materialization_backend = Arc::clone(&backend);
        let materialization_control = Arc::clone(&control);
        let materialization_event_sender = event_sender.clone();
        let materialization_worker = thread::Builder::new()
            .name(MATERIALIZATION_WORKER_NAME.to_string())
            .spawn(move || {
                let worker_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_materialization_worker(
                        materialization_backend.as_ref(),
                        &device_receiver,
                        &materialization_event_sender,
                        &materialization_control,
                    );
                }));
                if let Err(payload) = worker_result {
                    materialization_control.record_error(SchedulerError::WorkerPanicked {
                        worker: MATERIALIZATION_WORKER,
                        message: panic_message(payload.as_ref()),
                    });
                }
                // Discard any queued device results before allowing chromosome teardown.
                drop(device_receiver);
                let _ = materialization_finished.send(());
            })
            .map_err(|source| SchedulerError::WorkerSpawn {
                worker: MATERIALIZATION_WORKER,
                message: source.to_string(),
            })?;

        let compute_control = Arc::clone(&control);
        let compute_event_sender = event_sender;
        let pipeline_backend = Arc::clone(&backend);
        let compute_worker = match thread::Builder::new().name(COMPUTE_WORKER_NAME.to_string()).spawn(move || {
            // Keep the state outside the unwind boundary. A compute panic must be
            // published before cleanup starts, even when release itself panics.
            let mut chromosome = None;
            let worker_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_compute_worker(
                    backend.as_ref(),
                    &compute_receiver,
                    &device_sender,
                    &compute_event_sender,
                    &compute_control,
                    &mut chromosome,
                );
            }));
            if let Err(payload) = worker_result {
                compute_control.record_error(SchedulerError::WorkerPanicked {
                    worker: COMPUTE_WORKER,
                    message: panic_message(payload.as_ref()),
                });
            }

            // On abort, a prior batch can still be inside materialize_batch.
            // Disconnect its input first so an idle consumer can exit as well.
            drop(device_sender);
            #[cfg(test)]
            let _ = notify_compute_shutdown.send(());
            let _ = wait_for_materialization.recv();
            let cleanup = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if let Some(state) = chromosome {
                    backend.release_chromosome(state);
                }
                drain_command_states(backend.as_ref(), &compute_receiver);
            }));
            if let Err(payload) = cleanup {
                compute_control.record_error(SchedulerError::WorkerPanicked {
                    worker: COMPUTE_WORKER,
                    message: format!("chromosome release panicked: {}", panic_message(payload.as_ref())),
                });
            }
        }) {
            Ok(worker) => worker,
            Err(source) => {
                control.abort();
                drop(compute_sender);
                let _ = materialization_worker.join();
                return Err(SchedulerError::WorkerSpawn { worker: COMPUTE_WORKER, message: source.to_string() });
            }
        };

        Ok(Self {
            backend: pipeline_backend,
            group,
            compute_sender: Some(compute_sender),
            event_receiver,
            upload_worker: None,
            compute_worker: Some(compute_worker),
            materialization_worker: Some(materialization_worker),
            #[cfg(test)]
            compute_shutdown_started,
            control,
            state: PipelineSchedulerState::default(),
        })
    }

    /// Install an owned chromosome state after the shared pipeline is drained.
    ///
    /// # Errors
    ///
    /// Returns an error when prior batches remain pending or the pipeline has
    /// been closed, aborted, or failed.
    pub(crate) fn prepare_chromosome(
        &mut self,
        chromosome_state: Backend::ChromosomeState,
    ) -> SchedulerResult<(), Backend::Error> {
        self.ensure_running()?;
        if !self.is_drained() {
            let (submitted, completed) = self.batch_counts();
            return Err(SchedulerError::ChromosomeTransitionPending { submitted, completed });
        }
        if self.state.chromosome_release_pending {
            return Err(SchedulerError::ChromosomeReleasePending);
        }
        if self.state.chromosome_prepared {
            return Err(SchedulerError::ChromosomeAlreadyPrepared);
        }
        let sender = self.compute_sender.as_ref().ok_or(SchedulerError::Closed)?;
        if let Err(error) = sender.send(ComputeCommand::PrepareChromosome { state: chromosome_state }) {
            let scheduler_error = self.current_or_channel_error(TRANSFERRED_BATCH_QUEUE);
            release_command_state(self.backend.as_ref(), error.0);
            return Err(scheduler_error);
        }
        self.state.chromosome_prepared = true;
        Ok(())
    }

    /// Release one prepared chromosome and wait until backend destruction has completed.
    ///
    /// # Errors
    ///
    /// Returns an error unless every submitted group batch has been received,
    /// or when the pipeline has been closed, aborted, or failed.
    pub(crate) fn release_chromosome(&mut self) -> SchedulerResult<(), Backend::Error> {
        self.ensure_running()?;
        if !self.is_drained() {
            let (submitted, completed) = self.batch_counts();
            return Err(SchedulerError::ChromosomeTransitionPending { submitted, completed });
        }
        if self.state.chromosome_release_pending {
            return Err(SchedulerError::ChromosomeReleasePending);
        }
        if !self.state.chromosome_prepared {
            return Ok(());
        }
        let sender = self.compute_sender.as_ref().ok_or(SchedulerError::Closed)?;
        sender
            .send(ComputeCommand::ReleaseChromosome)
            .map_err(|_| self.current_or_channel_error(TRANSFERRED_BATCH_QUEUE))?;
        self.state.chromosome_prepared = false;
        self.state.chromosome_release_pending = true;
        match self.receive_scheduler_event()? {
            AssociationSchedulerEvent::ChromosomeReleased => Ok(()),
            AssociationSchedulerEvent::Completed(_) => Err(SchedulerError::InvalidBatch {
                message: "received a completed batch after the drained chromosome-release barrier".to_string(),
            }),
        }
    }

    /// Try to transfer and submit one decoded batch without blocking behind work.
    ///
    /// The first batch after a chromosome transition may briefly block until
    /// the compute worker consumes the preceding state command. Subsequent
    /// backpressure returns the decoded batch before transfer so the caller can
    /// drain completed output without increasing device residency.
    ///
    /// # Errors
    ///
    /// Returns an error when the batch is invalid, the pipeline has been closed
    /// or aborted, transfer fails, or a worker has failed.
    pub(crate) fn try_submit(
        &mut self,
        batch: ScheduledAssociationBatch,
    ) -> SchedulerResult<Option<ScheduledAssociationBatch>, Backend::Error> {
        batch.validate::<Backend::Error>()?;
        self.ensure_running()?;
        if !self.state.chromosome_prepared || self.state.chromosome_release_pending {
            return Err(SchedulerError::ChromosomeNotPrepared);
        }
        let next_submitted_batch_count =
            self.state.submitted_batch_count.checked_add(1).ok_or(SchedulerError::BatchCounterOverflow)?;
        let sender = self.compute_sender.as_ref().ok_or(SchedulerError::Closed)?;
        if !self.is_drained() && sender.is_full() {
            return Ok(Some(batch));
        }
        let ScheduledAssociationBatch { genotypes, metadata, active_trait_selection, posterior_info } = batch;
        let variant_start_index = genotypes.variant_start_index;
        let input = self
            .backend
            .transfer_batch(self.group, genotypes)
            .map_err(|source| SchedulerError::Backend { stage: TRANSFER_STAGE, source })?;
        let context = AssociationBatchContext { variant_start_index, metadata, active_trait_selection, posterior_info };
        // Reserve the same compute slot for a pending upload. A separate
        // readiness check must never increase the number of resident batches.
        let command = if self.backend.prefetch_uploads(&input) {
            let worker = match &self.upload_worker {
                Some(worker) => worker,
                None => self
                    .upload_worker
                    .insert(upload::Worker::start(Arc::clone(&self.backend), Arc::clone(&self.control))?),
            };
            let ready = worker.submit(input).map_err(|()| self.current_or_channel_error(upload::STAGE))?;
            ComputeCommand::PendingUpload { context, ready }
        } else {
            ComputeCommand::ComputeBatch { batch: TransferredAssociationBatch { context, input } }
        };
        sender.send(command).map_err(|_| self.current_or_channel_error(TRANSFERRED_BATCH_QUEUE))?;
        self.state.submitted_batch_count = next_submitted_batch_count;
        Ok(None)
    }

    /// Submit an already selected shared-source batch to an empty pipeline.
    ///
    /// Requiring a drained pipeline bounds selected inputs independently of the
    /// ordinary transfer queue. Shared-source delivery submits at most one input
    /// per group and drains both groups before advancing the source chunk.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid geometry, pending work, missing chromosome
    /// state, a closed pipeline, or a worker failure.
    pub(crate) fn submit_pretransferred(
        &mut self,
        context: AssociationBatchContext,
        input: Backend::TransferredInput,
        compute_variant_count: usize,
    ) -> SchedulerResult<(), Backend::Error> {
        if !self.is_drained() {
            return Err(SchedulerError::InvalidBatch {
                message: "shared-source submission requires a drained pipeline".to_string(),
            });
        }
        self.enqueue_pretransferred(context, input, compute_variant_count)
    }

    /// Submit a prepared input after the sole producer has observed queue capacity.
    pub(crate) fn enqueue_pretransferred(
        &mut self,
        context: AssociationBatchContext,
        input: Backend::TransferredInput,
        compute_variant_count: usize,
    ) -> SchedulerResult<(), Backend::Error> {
        self.ensure_running()?;
        if !self.state.chromosome_prepared || self.state.chromosome_release_pending {
            return Err(SchedulerError::ChromosomeNotPrepared);
        }
        if context.metadata.row_count() > compute_variant_count {
            return Err(SchedulerError::InvalidBatch {
                message: "prepared metadata exceeds the compute variant count".to_string(),
            });
        }
        let next_submitted_batch_count =
            self.state.submitted_batch_count.checked_add(1).ok_or(SchedulerError::BatchCounterOverflow)?;
        self.compute_sender
            .as_ref()
            .ok_or(SchedulerError::Closed)?
            .send(ComputeCommand::ComputeBatch { batch: TransferredAssociationBatch { context, input } })
            .map_err(|_| self.current_or_channel_error(TRANSFERRED_BATCH_QUEUE))?;
        self.state.submitted_batch_count = next_submitted_batch_count;
        Ok(())
    }

    /// Wait for the compute queue to open or return one completed batch.
    ///
    /// # Errors
    ///
    /// Returns a worker failure or a closed or aborted pipeline error.
    pub(crate) fn wait_for_capacity_or_result(
        &mut self,
    ) -> SchedulerResult<Option<CompletedAssociationBatch>, Backend::Error> {
        loop {
            self.ensure_running()?;
            let sender = self.compute_sender.as_ref().ok_or(SchedulerError::Closed)?;
            if !sender.is_full() {
                return Ok(None);
            }
            // Watch both queues without reserving a slot or transferring another
            // batch. Readiness can be spurious, so recheck before acting on it.
            let mut selection = crossbeam_channel::Select::new();
            selection.send(sender);
            let result = selection.recv(&self.event_receiver);
            if selection.ready_timeout(CHANNEL_POLL_INTERVAL) == Ok(result)
                && let Some(completed) = self.try_receive()?
            {
                return Ok(Some(completed));
            }
        }
    }

    /// Receive the next submitted batch.
    ///
    /// # Errors
    ///
    /// Returns the first worker or backend error, or reports an explicit abort.
    pub(crate) fn receive(&mut self) -> SchedulerResult<CompletedAssociationBatch, Backend::Error> {
        match self.receive_scheduler_event()? {
            AssociationSchedulerEvent::Completed(completed_batch) => Ok(completed_batch),
            AssociationSchedulerEvent::ChromosomeReleased => Err(SchedulerError::InvalidBatch {
                message: "unexpected chromosome release outside a drained transition".to_string(),
            }),
        }
    }

    /// Try to receive one completed batch without blocking.
    ///
    /// # Errors
    ///
    /// Returns the first worker or backend error, or reports an explicit abort.
    pub(crate) fn try_receive(&mut self) -> SchedulerResult<Option<CompletedAssociationBatch>, Backend::Error> {
        match self.try_receive_scheduler_event()? {
            Some(AssociationSchedulerEvent::Completed(completed_batch)) => Ok(Some(completed_batch)),
            Some(AssociationSchedulerEvent::ChromosomeReleased) => Err(SchedulerError::InvalidBatch {
                message: "unexpected chromosome release outside a drained transition".to_string(),
            }),
            None => Ok(None),
        }
    }

    fn receive_scheduler_event(&mut self) -> SchedulerResult<AssociationSchedulerEvent, Backend::Error> {
        self.control.check_active()?;
        if !self.has_pending_event() {
            return Err(SchedulerError::NoPendingBatch);
        }
        loop {
            match self.event_receiver.recv_timeout(CHANNEL_POLL_INTERVAL) {
                Ok(event) => return self.record_event(event),
                Err(RecvTimeoutError::Timeout) => self.control.check_active()?,
                Err(RecvTimeoutError::Disconnected) => {
                    self.control.check_active()?;
                    return Err(SchedulerError::ChannelDisconnected { queue: COMPLETED_BATCH_QUEUE });
                }
            }
        }
    }

    fn try_receive_scheduler_event(&mut self) -> SchedulerResult<Option<AssociationSchedulerEvent>, Backend::Error> {
        self.control.check_active()?;
        match self.event_receiver.try_recv() {
            Ok(event) => self.record_event(event).map(Some),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                self.control.check_active()?;
                if !self.has_pending_event() && self.compute_sender.is_none() {
                    Ok(None)
                } else {
                    Err(SchedulerError::ChannelDisconnected { queue: COMPLETED_BATCH_QUEUE })
                }
            }
        }
    }

    /// Return whether every submitted batch has been received by the caller.
    #[must_use]
    pub(crate) fn is_drained(&self) -> bool {
        self.state.submitted_batch_count == self.state.completed_batch_count
    }

    /// Close the transferred-batch input so queued work can complete.
    pub(crate) fn close_submission(&mut self) {
        self.state.chromosome_prepared = false;
        self.state.chromosome_release_pending = false;
        self.compute_sender.take();
    }

    /// Join compute followed by materialization after all results were drained.
    ///
    /// # Errors
    ///
    /// Returns the first worker or backend error, including a worker panic.
    pub(crate) fn join(&mut self) -> SchedulerResult<(), Backend::Error> {
        if self.compute_sender.is_some() {
            return Err(SchedulerError::SubmissionOpen);
        }
        if !self.is_drained() {
            let (submitted, completed) = self.batch_counts();
            return Err(SchedulerError::PendingBatches { submitted, completed });
        }
        self.join_workers();
        match self.control.take_error() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn ensure_running(&self) -> SchedulerResult<(), Backend::Error> {
        self.control.check_active()?;
        if self.compute_sender.is_none() {
            return Err(SchedulerError::Closed);
        }
        Ok(())
    }

    fn current_or_channel_error(&self, queue: &'static str) -> SchedulerError<Backend::Error> {
        self.control.take_error().unwrap_or(SchedulerError::ChannelDisconnected { queue })
    }

    fn batch_counts(&self) -> (usize, usize) {
        (self.state.submitted_batch_count, self.state.completed_batch_count)
    }

    fn has_pending_event(&self) -> bool {
        self.state.submitted_batch_count != self.state.completed_batch_count || self.state.chromosome_release_pending
    }

    fn record_event(
        &mut self,
        event: AssociationSchedulerEvent,
    ) -> SchedulerResult<AssociationSchedulerEvent, Backend::Error> {
        match &event {
            AssociationSchedulerEvent::Completed(_) => {
                if self.state.completed_batch_count >= self.state.submitted_batch_count {
                    return Err(SchedulerError::InvalidBatch {
                        message: "pipeline produced more completed batches than were submitted".to_string(),
                    });
                }
                self.state.completed_batch_count =
                    self.state.completed_batch_count.checked_add(1).ok_or(SchedulerError::BatchCounterOverflow)?;
            }
            AssociationSchedulerEvent::ChromosomeReleased => {
                if !self.state.chromosome_release_pending {
                    return Err(SchedulerError::InvalidBatch { message: "unexpected chromosome release".to_string() });
                }
                self.state.chromosome_release_pending = false;
            }
        }
        Ok(event)
    }

    fn join_workers(&mut self) {
        if let Some(worker) = self.upload_worker.take() {
            worker.join(&self.control);
        }
        if let Some(worker) = self.compute_worker.take()
            && let Err(payload) = worker.join()
        {
            self.control.record_error(SchedulerError::WorkerPanicked {
                worker: COMPUTE_WORKER,
                message: panic_message(payload.as_ref()),
            });
        }
        if let Some(worker) = self.materialization_worker.take()
            && let Err(payload) = worker.join()
        {
            self.control.record_error(SchedulerError::WorkerPanicked {
                worker: MATERIALIZATION_WORKER,
                message: panic_message(payload.as_ref()),
            });
        }
    }
}

impl<Backend> Drop for AssociationBatchPipeline<'_, Backend>
where
    Backend: AssociationBackend + 'static,
{
    fn drop(&mut self) {
        self.control.abort();
        self.compute_sender.take();
        self.join_workers();
    }
}

fn run_compute_worker<Backend>(
    backend: &Backend,
    compute_receiver: &Receiver<ComputeCommand<Backend::ChromosomeState, Backend::TransferredInput>>,
    device_sender: &Sender<DeviceAssociationBatch<Backend::DeviceResult>>,
    event_sender: &Sender<AssociationSchedulerEvent>,
    control: &SchedulerControl<Backend::Error>,
    chromosome: &mut Option<Backend::ChromosomeState>,
) where
    Backend: AssociationBackend,
{
    while let Ok(command) = compute_receiver.recv() {
        if control.is_aborted() {
            release_command_state(backend, command);
            break;
        }
        let transferred_batch = match command {
            ComputeCommand::PrepareChromosome { state } => {
                if chromosome.is_some() {
                    backend.release_chromosome(state);
                    control.record_error(SchedulerError::ChromosomeAlreadyPrepared);
                    break;
                }
                *chromosome = Some(state);
                continue;
            }
            ComputeCommand::ReleaseChromosome => {
                let Some(chromosome_state) = chromosome.take() else {
                    control.record_error(SchedulerError::ChromosomeNotPrepared);
                    break;
                };
                backend.release_chromosome(chromosome_state);
                if !send_scheduler_event(event_sender, AssociationSchedulerEvent::ChromosomeReleased, control) {
                    break;
                }
                continue;
            }
            ComputeCommand::ComputeBatch { batch } => batch,
            ComputeCommand::PendingUpload { context, ready } => {
                let Ok(input) = ready.recv() else {
                    if !control.is_aborted() {
                        control.record_error(SchedulerError::ChannelDisconnected { queue: upload::STAGE });
                    }
                    break;
                };
                if control.is_aborted() {
                    break;
                }
                TransferredAssociationBatch { context, input }
            }
        };
        let Some(active_chromosome_state) = chromosome.as_ref() else {
            control.record_error(SchedulerError::ChromosomeNotPrepared);
            break;
        };
        let TransferredAssociationBatch { context, input } = transferred_batch;
        let device_result = match backend.compute_batch(active_chromosome_state, input) {
            Ok(result) => result,
            Err(source) => {
                control.record_error(SchedulerError::Backend { stage: COMPUTE_WORKER, source });
                break;
            }
        };
        if control.is_aborted() {
            break;
        }
        if device_sender.send(DeviceAssociationBatch { context, device_result }).is_err() {
            if !control.is_aborted() {
                control.record_error(SchedulerError::ChannelDisconnected { queue: DEVICE_RESULT_QUEUE });
            }
            break;
        }
    }
}

fn run_materialization_worker<Backend>(
    backend: &Backend,
    device_receiver: &Receiver<DeviceAssociationBatch<Backend::DeviceResult>>,
    event_sender: &Sender<AssociationSchedulerEvent>,
    control: &SchedulerControl<Backend::Error>,
) where
    Backend: AssociationBackend,
{
    while let Ok(device_batch) = device_receiver.recv() {
        if control.is_aborted() {
            break;
        }
        let active_trait_indices = match &device_batch.context.active_trait_selection {
            ActiveTraitSelection::All => None,
            ActiveTraitSelection::Indices(indices) => Some(indices.as_slice()),
        };
        let logical_variant_count = device_batch.context.metadata.row_count();
        let materialized =
            match backend.materialize_batch(device_batch.device_result, active_trait_indices, logical_variant_count) {
                Ok(result) => result,
                Err(source) => {
                    control.record_error(SchedulerError::Backend { stage: MATERIALIZATION_WORKER, source });
                    break;
                }
            };
        let MaterializedAssociationBatch { association, genotype_statistics } = materialized;
        let statistics = match CompletedGenotypeStatistics::try_from(genotype_statistics) {
            Ok(statistics) => statistics,
            Err(source) => {
                control.record_error(SchedulerError::Genotype(source));
                break;
            }
        };
        let event = AssociationSchedulerEvent::Completed(CompletedAssociationBatch {
            context: device_batch.context,
            statistics,
            result: association,
        });
        if !send_scheduler_event(event_sender, event, control) {
            return;
        }
    }
}

fn send_scheduler_event<BackendError>(
    sender: &Sender<AssociationSchedulerEvent>,
    event: AssociationSchedulerEvent,
    control: &SchedulerControl<BackendError>,
) -> bool {
    let mut pending_event = event;
    loop {
        if control.is_aborted() {
            return false;
        }
        match sender.send_timeout(pending_event, CHANNEL_POLL_INTERVAL) {
            Ok(()) => return true,
            Err(SendTimeoutError::Timeout(returned_event)) => pending_event = returned_event,
            Err(SendTimeoutError::Disconnected(_)) => {
                if !control.is_aborted() {
                    control.record_error(SchedulerError::ChannelDisconnected { queue: COMPLETED_BATCH_QUEUE });
                }
                return false;
            }
        }
    }
}

fn release_command_state<Backend>(
    backend: &Backend,
    command: ComputeCommand<Backend::ChromosomeState, Backend::TransferredInput>,
) where
    Backend: AssociationBackend,
{
    if let ComputeCommand::PrepareChromosome { state } = command {
        backend.release_chromosome(state);
    }
}

fn drain_command_states<Backend>(
    backend: &Backend,
    receiver: &Receiver<ComputeCommand<Backend::ChromosomeState, Backend::TransferredInput>>,
) where
    Backend: AssociationBackend,
{
    while let Ok(command) = receiver.try_recv() {
        release_command_state(backend, command);
    }
}

fn validate_variant_column_length<BackendError>(
    name: &str,
    observed: usize,
    expected: usize,
) -> SchedulerResult<(), BackendError> {
    if observed != expected {
        return Err(SchedulerError::InvalidBatch {
            message: format!("{name} contains {observed} values, expected {expected}"),
        });
    }
    Ok(())
}

fn validate_decoded_batch<BackendError>(
    batch: &GenotypeBatch,
    genotypes: &OwnedGenotypeBuffer,
    statistics: &g_genotype::ChunkStats,
) -> SchedulerResult<(), BackendError> {
    let genotype_value_count = batch.compute_variant_count.checked_mul(batch.sample_count).ok_or_else(|| {
        SchedulerError::InvalidBatch { message: "variant and sample counts overflow the host index width".to_string() }
    })?;
    let expected_genotype_value_count = match genotypes {
        OwnedGenotypeBuffer::Dosage(_) | OwnedGenotypeBuffer::BinaryDosage(_) => genotype_value_count,
        OwnedGenotypeBuffer::Packed8(_) => {
            genotype_value_count.checked_mul(2).ok_or_else(|| SchedulerError::InvalidBatch {
                message: "packed8 genotype dimensions overflow the host index width".to_string(),
            })?
        }
    };
    let observed_genotype_value_count = match genotypes {
        OwnedGenotypeBuffer::Dosage(values) => values.len(),
        OwnedGenotypeBuffer::BinaryDosage(values) => values.len(),
        OwnedGenotypeBuffer::Packed8(values) => values.len(),
    };
    if observed_genotype_value_count != expected_genotype_value_count {
        return Err(SchedulerError::InvalidBatch {
            message: format!(
                "genotype buffer contains {observed_genotype_value_count} values, expected {expected_genotype_value_count}"
            ),
        });
    }
    validate_variant_column_length(
        "allele-one frequency",
        statistics.output.allele_one_frequency.len(),
        batch.logical_variant_count,
    )?;
    validate_variant_column_length(
        "observation count",
        statistics.output.observation_count.len(),
        batch.logical_variant_count,
    )?;
    validate_variant_column_length(
        "INFO score",
        statistics.output.info_score.values.len(),
        batch.logical_variant_count,
    )?;
    validate_variant_column_length(
        "INFO validity bitmap",
        statistics.output.info_score.validity_bytes.len(),
        batch.logical_variant_count.div_ceil(8),
    )?;
    validate_variant_column_length(
        "genotype mean",
        statistics.compute.genotype_mean.len(),
        batch.compute_variant_count,
    )?;
    if let Some(imputed_dosage_square_sum) = statistics.compute.imputed_dosage_square_sum.as_ref() {
        validate_variant_column_length(
            "imputed dosage square sum",
            imputed_dosage_square_sum.len(),
            batch.compute_variant_count,
        )?;
    }
    if let Some(sparse_candidate_mask) = statistics.compute.sparse_candidate_mask.as_ref() {
        validate_variant_column_length(
            "rare sparse Firth candidate mask",
            sparse_candidate_mask.len(),
            batch.compute_variant_count,
        )?;
    }
    Ok(())
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload.downcast_ref::<&str>().map_or_else(
        || payload.downcast_ref::<String>().cloned().unwrap_or_else(|| "unknown panic payload".to_string()),
        |message| (*message).to_string(),
    )
}
