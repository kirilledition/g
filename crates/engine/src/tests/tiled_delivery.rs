//! Shared-source delivery regression tests through the real output lifecycle.

use std::fmt::Write;
use std::sync::atomic::AtomicBool;

use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SharedFailure {
    None,
    PrepareSource,
    MissingSource,
    SelectSecondGroup,
    MissingSelection,
    ComputeSecondGroup,
    MaterializeSecondGroup,
}

struct SharedGroup {
    identifier: usize,
    sample_count: usize,
    trait_count: usize,
}

struct SharedChromosome {
    group_identifier: usize,
    prediction_marker: u64,
}

struct SharedSource {
    variant_start_index: usize,
    logical_variant_count: usize,
    compute_variant_count: usize,
}

struct SharedInput {
    group_identifier: usize,
    variant_start_index: usize,
    logical_variant_count: usize,
    sample_count: usize,
    trait_count: usize,
}

#[derive(Debug, Eq, PartialEq)]
struct SharedMaterialization {
    group_identifier: usize,
    variant_start_index: usize,
    trait_count: usize,
    active_trait_indices: Option<Vec<usize>>,
}

struct PreservedPart {
    path: std::path::PathBuf,
    bytes: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SharedSynchronizationMode {
    ReleaseWhenSecondSelectionFails,
    ReleaseWhenSecondComputeStarts,
}

struct SharedSynchronization {
    mode: SharedSynchronizationMode,
    entered_sender: Sender<()>,
    entered_receiver: Receiver<()>,
    release_sender: Sender<()>,
    release_receiver: Receiver<()>,
    materialization_pending: AtomicBool,
}

impl SharedSynchronization {
    fn new(mode: SharedSynchronizationMode) -> Self {
        let (entered_sender, entered_receiver) = crossbeam_channel::bounded(1);
        let (release_sender, release_receiver) = crossbeam_channel::bounded(1);
        Self {
            mode,
            entered_sender,
            entered_receiver,
            release_sender,
            release_receiver,
            materialization_pending: AtomicBool::new(false),
        }
    }
}

struct SharedMaterializationGuard<'backend> {
    backend: &'backend SharedBackend,
}

impl Drop for SharedMaterializationGuard<'_> {
    fn drop(&mut self) {
        self.backend
            .synchronization
            .as_ref()
            .expect("guard owns a synchronized materialization")
            .materialization_pending
            .store(false, Ordering::SeqCst);
        self.backend.record("first_materialization_finished".to_string());
    }
}

fn shared_statistic_columns<Value: From<f32> + Clone>(
    trait_count: usize,
    variant_count: usize,
) -> g_output::StatisticColumns<Value> {
    let value_count = trait_count * variant_count;
    g_output::StatisticColumns {
        trait_count,
        variant_count,
        beta: vec![Value::from(1.0); value_count],
        standard_error: vec![Value::from(1.0); value_count],
        chi_squared: vec![Value::from(2.0); value_count],
        log10_p_value: vec![Value::from(3.0); value_count],
        correction_code: None,
    }
}

struct SharedBackend {
    association_mode: g_plan::AssociationMode,
    correction: g_plan::BinaryFallbackMethod,
    failure: SharedFailure,
    supported: bool,
    allow_dosage: bool,
    events: Mutex<Vec<String>>,
    prepared_group_count: AtomicUsize,
    materialized_count: AtomicUsize,
    materializations: Mutex<Vec<SharedMaterialization>>,
    source_mutation_path: Option<std::path::PathBuf>,
    synchronization: Option<SharedSynchronization>,
}

impl SharedBackend {
    fn new(failure: SharedFailure) -> Self {
        Self {
            association_mode: g_plan::AssociationMode::Regenie2Linear,
            correction: g_plan::BinaryFallbackMethod::ScoreOnly,
            failure,
            supported: true,
            allow_dosage: false,
            events: Mutex::new(Vec::new()),
            prepared_group_count: AtomicUsize::new(0),
            materialized_count: AtomicUsize::new(0),
            materializations: Mutex::new(Vec::new()),
            source_mutation_path: None,
            synchronization: None,
        }
    }

    fn record(&self, event: String) {
        self.events.lock().expect("shared backend event lock is available").push(event);
    }

    fn events(&self) -> Vec<String> {
        self.events.lock().expect("shared backend event lock is available").clone()
    }

    fn with_synchronization(failure: SharedFailure, mode: SharedSynchronizationMode) -> Self {
        Self { synchronization: Some(SharedSynchronization::new(mode)), ..Self::new(failure) }
    }

    fn hold_first_materialization(
        &self,
        input: &SharedInput,
    ) -> Result<Option<SharedMaterializationGuard<'_>>, TestBackendError> {
        let Some(synchronization) =
            self.synchronization.as_ref().filter(|_| input.group_identifier == 0 && input.variant_start_index == 0)
        else {
            return Ok(None);
        };
        synchronization.materialization_pending.store(true, Ordering::SeqCst);
        let guard = SharedMaterializationGuard { backend: self };
        self.record("first_materialization_waiting".to_string());
        synchronization
            .entered_sender
            .send_timeout((), TEST_SYNCHRONIZATION_TIMEOUT)
            .map_err(|_| TestBackendError("first materialization entry notification timed out"))?;
        synchronization
            .release_receiver
            .recv_timeout(TEST_SYNCHRONIZATION_TIMEOUT)
            .map_err(|_| TestBackendError("first materialization release timed out"))?;
        Ok(Some(guard))
    }
}

impl AssociationBackend for SharedBackend {
    type GroupState = SharedGroup;
    type ChromosomeState = SharedChromosome;
    type TransferredInput = SharedInput;
    type SharedSourceBatch = SharedSource;
    type DeviceResult = SharedInput;
    type Error = TestBackendError;

    fn genotype_delivery_capability(&self) -> GenotypeDeliveryCapability {
        GenotypeDeliveryCapability::RawDeflatePacked8
    }

    fn supports_shared_source_batches(&self) -> bool {
        self.supported
    }

    fn prepare_shared_source(&self, input: GenotypeBatch) -> Result<Option<SharedSource>, Self::Error> {
        assert!(matches!(input.payload, GenotypeBatchPayload::CompressedPacked8(_)));
        assert_eq!(input.sample_count, 4, "shared decoding must preserve every source sample");
        self.record(format!("source:{}", input.variant_start_index));
        match self.failure {
            SharedFailure::PrepareSource => return Err(TestBackendError("prepare_shared_source")),
            SharedFailure::MissingSource => return Ok(None),
            _ => {}
        }
        Ok(Some(SharedSource {
            variant_start_index: input.variant_start_index,
            logical_variant_count: input.logical_variant_count,
            compute_variant_count: input.compute_variant_count,
        }))
    }

    fn select_shared_source(
        &self,
        group: &SharedGroup,
        source: &SharedSource,
    ) -> Result<Option<SharedInput>, Self::Error> {
        assert!(source.logical_variant_count <= source.compute_variant_count);
        self.record(format!("select:{}:{}", group.identifier, source.variant_start_index));
        if group.identifier == 1 {
            if let Some(synchronization) = &self.synchronization {
                synchronization
                    .entered_receiver
                    .recv_timeout(TEST_SYNCHRONIZATION_TIMEOUT)
                    .map_err(|_| TestBackendError("second selection did not observe pending materialization"))?;
                assert!(synchronization.materialization_pending.load(Ordering::SeqCst));
                self.record("second_selection_with_pending_first".to_string());
                if synchronization.mode == SharedSynchronizationMode::ReleaseWhenSecondSelectionFails {
                    // The chromosome must outlive this operation, so its release
                    // cannot be the signal that allows materialization to finish.
                    synchronization.release_sender.try_send(()).expect("unblock the first materialization");
                }
            }
            match self.failure {
                SharedFailure::SelectSecondGroup => return Err(TestBackendError("select_shared_source")),
                SharedFailure::MissingSelection => return Ok(None),
                _ => {}
            }
        }
        Ok(Some(SharedInput {
            group_identifier: group.identifier,
            variant_start_index: source.variant_start_index,
            logical_variant_count: source.logical_variant_count,
            sample_count: group.sample_count,
            trait_count: group.trait_count,
        }))
    }

    fn release_shared_source(&self, source: SharedSource) {
        assert!(
            !self
                .synchronization
                .as_ref()
                .is_some_and(|synchronization| synchronization.materialization_pending.load(Ordering::SeqCst)),
            "source must outlive pending materialization"
        );
        self.record(format!("release_source:{}", source.variant_start_index));
    }

    fn prepare_group(&self, input: GroupPreparationInput) -> Result<SharedGroup, Self::Error> {
        let identifier = self.prepared_group_count.fetch_add(1, Ordering::SeqCst);
        match input.genotype_transfer {
            crate::backend::GenotypeTransferPreparation::CompressedPacked8(transfer) => {
                assert_eq!(transfer.file_sample_count, 4);
                assert_eq!(transfer.selected_sample_count, 3, "each fixture group excludes a different source sample");
                assert_eq!(transfer.selected_sample_count, input.phenotypes.sample_count);
            }
            crate::backend::GenotypeTransferPreparation::Host if self.allow_dosage => {
                self.record(format!("host_only:{identifier}"));
            }
            crate::backend::GenotypeTransferPreparation::Host => {
                return Err(TestBackendError("expected compressed group transfer"));
            }
        }
        self.record(format!("group:{identifier}"));
        Ok(SharedGroup {
            identifier,
            sample_count: input.phenotypes.sample_count,
            trait_count: input.phenotypes.trait_count,
        })
    }

    fn release_group(&self, group: SharedGroup) {
        self.record(format!("release_group:{}", group.identifier));
    }

    fn prepare_chromosome(
        &self,
        group: &SharedGroup,
        predictions: g_input::ChromosomePredictionMatrix,
    ) -> Result<PreparedChromosome<SharedChromosome>, Self::Error> {
        assert_eq!(predictions.sample_count, group.sample_count);
        assert_eq!(predictions.trait_count, group.trait_count);
        // Fixture rows contain a chromosome-specific constant for every sample.
        let prediction_marker = predictions.prediction_values[0].to_bits();
        self.record(format!("chromosome:{}:{prediction_marker}", group.identifier));
        Ok(PreparedChromosome {
            state: SharedChromosome { group_identifier: group.identifier, prediction_marker },
            null_logistic_converged: None,
        })
    }

    fn release_chromosome(&self, chromosome: SharedChromosome) {
        self.record(format!("release_chromosome:{}:{}", chromosome.group_identifier, chromosome.prediction_marker));
    }

    fn transfer_batch(&self, group: &SharedGroup, input: GenotypeBatch) -> Result<SharedInput, Self::Error> {
        assert_eq!(input.sample_count, group.sample_count);
        match input.payload {
            GenotypeBatchPayload::CompressedPacked8(_) => {
                self.record(format!("transfer:{}:{}", group.identifier, input.variant_start_index));
            }
            GenotypeBatchPayload::Decoded { genotypes: OwnedGenotypeBuffer::Dosage(values), statistics }
                if self.allow_dosage =>
            {
                assert_eq!(values.len(), input.compute_variant_count * input.sample_count);
                assert_eq!(statistics.output.observation_count.len(), input.logical_variant_count);
                assert_eq!(statistics.compute.imputed_dosage_square_sum.unwrap().len(), input.compute_variant_count);
                self.record(format!(
                    "dosage:{}:{}:{:?}",
                    group.identifier, input.variant_start_index, statistics.output.observation_count
                ));
            }
            GenotypeBatchPayload::Decoded { .. } => return Err(TestBackendError("unexpected host batch")),
            GenotypeBatchPayload::Hardcalls(_) => return Err(TestBackendError("unexpected hardcall batch")),
        }
        Ok(SharedInput {
            group_identifier: group.identifier,
            variant_start_index: input.variant_start_index,
            logical_variant_count: input.logical_variant_count,
            sample_count: group.sample_count,
            trait_count: group.trait_count,
        })
    }

    fn compute_batch(&self, chromosome: &SharedChromosome, input: SharedInput) -> Result<SharedInput, Self::Error> {
        assert_eq!(chromosome.group_identifier, input.group_identifier);
        self.record(format!("compute:{}:{}", input.group_identifier, input.variant_start_index));
        if input.group_identifier == 1
            && let Some(synchronization) = self.synchronization.as_ref().filter(|synchronization| {
                synchronization.mode == SharedSynchronizationMode::ReleaseWhenSecondComputeStarts
            })
        {
            self.record("second_compute_releases_first_materialization".to_string());
            synchronization
                .release_sender
                .send_timeout((), TEST_SYNCHRONIZATION_TIMEOUT)
                .map_err(|_| TestBackendError("second compute could not release first materialization"))?;
        }
        if self.failure == SharedFailure::ComputeSecondGroup && input.group_identifier == 1 {
            return Err(TestBackendError("compute"));
        }
        Ok(input)
    }

    fn materialize_batch(
        &self,
        result: SharedInput,
        active_trait_indices: Option<&[usize]>,
        logical_variant_count: usize,
    ) -> Result<MaterializedAssociationBatch, Self::Error> {
        self.record(format!("materialize:{}:{}", result.group_identifier, result.variant_start_index));
        let _materialization_guard = self.hold_first_materialization(&result)?;
        self.materializations.lock().expect("materialization observations remain available").push(
            SharedMaterialization {
                group_identifier: result.group_identifier,
                variant_start_index: result.variant_start_index,
                trait_count: result.trait_count,
                active_trait_indices: active_trait_indices.map(<[usize]>::to_vec),
            },
        );
        if self.failure == SharedFailure::MaterializeSecondGroup && result.group_identifier == 1 {
            return Err(TestBackendError("materialize"));
        }
        assert_eq!(logical_variant_count, result.logical_variant_count);
        if self.materialized_count.fetch_add(1, Ordering::SeqCst) == 0
            && let Some(path) = &self.source_mutation_path
        {
            // Replace the path while the original mapping remains safely readable.
            let replacement_path = path.with_extension("replacement.bgen");
            let mut replacement = std::fs::read(path).expect("source fixture remains readable");
            replacement.push(0);
            std::fs::write(&replacement_path, replacement).expect("replacement source is written");
            std::fs::rename(replacement_path, path).expect("source identity changes after first consumer");
        }
        let trait_count = active_trait_indices.map_or(result.trait_count, <[usize]>::len);
        let association = match (self.association_mode, self.correction) {
            (g_plan::AssociationMode::Regenie2Linear, _) => {
                Regenie2StatisticBatch::Linear(shared_statistic_columns(trait_count, logical_variant_count))
            }
            (g_plan::AssociationMode::Regenie2Binary, g_plan::BinaryFallbackMethod::ScoreOnly) => {
                Regenie2StatisticBatch::Binary(shared_statistic_columns(trait_count, logical_variant_count))
            }
            (g_plan::AssociationMode::Regenie2Binary, g_plan::BinaryFallbackMethod::FirthApproximate) => {
                let mut columns = shared_statistic_columns(trait_count, logical_variant_count);
                columns.correction_code = Some(vec![0; trait_count * logical_variant_count]);
                Regenie2StatisticBatch::BinaryFirth(columns)
            }
        };
        let mut statistics = build_output_statistics(logical_variant_count);
        statistics.observation_count =
            vec![i32::try_from(result.sample_count).expect("fixture sample count fits i32"); logical_variant_count];
        Ok(MaterializedAssociationBatch {
            association,
            genotype_statistics: MaterializedGenotypeStatistics::Ready(statistics),
        })
    }
}

enum SharedInterruption {
    AfterMaterialization(usize),
    AfterEvent(String),
}

struct SharedHooks {
    backend: Arc<SharedBackend>,
    interruption: Option<SharedInterruption>,
}

impl crate::run::RunHooks for SharedHooks {
    type BackendError = TestBackendError;
    type Error = TestBackendError;

    fn check_interruption(&mut self) -> Result<(), Self::Error> {
        let interrupted = match &self.interruption {
            Some(SharedInterruption::AfterMaterialization(limit)) => {
                self.backend.materialized_count.load(Ordering::SeqCst) >= *limit
            }
            Some(SharedInterruption::AfterEvent(event)) => self.backend.events().contains(event),
            None => false,
        };
        if interrupted { Err(TestBackendError("interrupt")) } else { Ok(()) }
    }

    fn interruption_signal_name(error: &Self::Error) -> Option<&str> {
        (error.0 == "interrupt").then_some("SIGINT")
    }

    fn backend_interruption_error(_error: &Self::BackendError) -> Option<Self::Error> {
        None
    }
}

fn compressed_fixture(chromosomes: &[&str]) -> RunPreparationFixture {
    compressed_fixture_with_missing(chromosomes, &[])
}

fn compressed_fixture_with_missing(chromosomes: &[&str], missing_variants: &[usize]) -> RunPreparationFixture {
    let fixture = RunPreparationFixture::new();
    let mut bytes = Vec::new();
    for header_value in [20_u32, 20, u32::try_from(chromosomes.len()).expect("small fixture"), 4] {
        bytes.extend_from_slice(&header_value.to_le_bytes());
    }
    bytes.extend_from_slice(b"bgen");
    bytes.extend_from_slice(&9_u32.to_le_bytes());
    for (variant_index, chromosome) in chromosomes.iter().enumerate() {
        let variant_identifier = format!("variant-{variant_index}");
        let reference_identifier = format!("rs-{variant_index}");
        for identifier in [variant_identifier.as_str(), reference_identifier.as_str(), *chromosome] {
            bytes.extend_from_slice(&u16::try_from(identifier.len()).expect("short BGEN identifier").to_le_bytes());
            bytes.extend_from_slice(identifier.as_bytes());
        }
        bytes.extend_from_slice(&u32::try_from(variant_index + 1).expect("small variant index").to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        for allele in *b"AG" {
            bytes.extend_from_slice(&1_u32.to_le_bytes());
            bytes.push(allele);
        }
        let compressed: &[u8] = if missing_variants.contains(&variant_index) {
            // Only the first file sample is missing. The second phenotype excludes it.
            &[
                120, 156, 99, 97, 96, 96, 96, 98, 96, 98, 106, 98, 98, 98, 98, 224, 96, 96, 248, 15, 70, 0, 17, 115, 2,
                153,
            ]
        } else {
            &[120, 156, 99, 97, 96, 96, 96, 98, 96, 2, 3, 6, 14, 6, 134, 255, 96, 4, 0, 10, 115, 2, 25]
        };
        bytes.extend_from_slice(&u32::try_from(compressed.len() + 4).unwrap().to_le_bytes());
        bytes.extend_from_slice(&22_u32.to_le_bytes());
        bytes.extend_from_slice(compressed);
    }
    std::fs::write(fixture.directory.join("input.bgen"), bytes).expect("compressed source fixture is written");
    let mut predictions =
        "FID_IID family-1_individual-1 family-2_individual-2 family-3_individual-3 family-4_individual-4\n".to_string();
    for (chromosome_index, chromosome) in chromosomes.iter().copied().collect::<BTreeSet<_>>().into_iter().enumerate() {
        let marker = chromosome_index + 1;
        writeln!(predictions, "{chromosome} {marker} {marker} {marker} {marker}")
            .expect("fixture prediction row formats into a string");
    }
    fixture.write("predictions.loco", &predictions);
    fixture
}

fn shared_run_plan(fixture: &RunPreparationFixture) -> g_plan::RunPlan {
    let mut plan = fixture.run_plan();
    plan.association_mode = g_plan::AssociationMode::Regenie2Linear;
    plan.compute.device = g_plan::Device::Gpu;
    plan.compute.cpu_thread_count = None;
    plan.chunk_size = 1;
    plan
}

fn execute_shared(
    plan: g_plan::RunPlan,
    backend: &Arc<SharedBackend>,
    interruption: Option<SharedInterruption>,
) -> Result<Vec<crate::PhenotypeRunArtifact>, crate::EngineRunError<TestBackendError>> {
    let mut hooks = SharedHooks { backend: Arc::clone(backend), interruption };
    crate::execute_coordinated_run(
        plan,
        String::new(),
        |_, _, _| Ok(Arc::clone(backend)),
        &mut hooks,
        &g_runtime::TelemetryRunSession::default(),
        "shared-source-test",
        None,
    )
}

fn event_count(events: &[String], prefix: &str) -> usize {
    events.iter().filter(|event| event.starts_with(prefix)).count()
}

fn event_position(events: &[String], value: &str) -> usize {
    events.iter().position(|event| event == value).unwrap_or_else(|| panic!("missing event {value}: {events:?}"))
}

fn assert_released_groups(events: &[String], group_count: usize) {
    assert_eq!(event_count(events, "release_group:"), group_count, "{events:?}");
    for identifier in 0..group_count {
        let release_position = event_position(events, &format!("release_group:{identifier}"));
        assert_eq!(events.iter().filter(|event| **event == format!("release_group:{identifier}")).count(), 1);
        assert!(
            events.iter().enumerate().all(|(position, event)| {
                !(event.starts_with("release_chromosome:") || event.starts_with("release_source:"))
                    || position < release_position
            }),
            "device owners must be released before group state: {events:?}"
        );
    }
}

#[test]
fn overlapping_groups_decode_each_source_once_and_finish_real_outputs() {
    let fixture = compressed_fixture(&["1", "1", "2"]);
    let backend = Arc::new(SharedBackend::new(SharedFailure::None));
    let mut plan = shared_run_plan(&fixture);
    plan.chunk_size = 2;
    let artifacts = execute_shared(plan, &backend, None).expect("two groups complete with a padded final chunk");
    assert_eq!(artifacts.len(), 2);
    let events = backend.events();
    assert_eq!(event_count(&events, "source:"), 2, "{events:?}");
    assert_eq!(event_count(&events, "select:"), 4, "{events:?}");
    assert_eq!(event_count(&events, "transfer:"), 0, "{events:?}");
    assert_eq!(event_count(&events, "release_source:"), 2, "{events:?}");
    for variant_index in [0, 2] {
        let released = event_position(&events, &format!("release_source:{variant_index}"));
        for identifier in 0..2 {
            assert!(event_position(&events, &format!("materialize:{identifier}:{variant_index}")) < released);
        }
    }
    assert_released_groups(&events, 2);
    for phenotype_name in ["trait-a", "trait-b"] {
        let manifest = fixture.manifest(phenotype_name);
        assert_eq!(manifest["status"], "completed");
        assert_eq!(manifest["committed_chunks"].as_array().expect("commit array").len(), 2);
    }
}

#[test]
fn singleton_and_unsupported_backends_use_existing_compressed_transfer() {
    for single_group in [false, true] {
        let fixture = compressed_fixture(&["1", "2"]);
        let mut plan = shared_run_plan(&fixture);
        if single_group {
            plan.phenotype_runs.truncate(1);
        }
        let backend = Arc::new(SharedBackend { supported: single_group, ..SharedBackend::new(SharedFailure::None) });
        execute_shared(plan, &backend, None).expect("ordinary compressed delivery remains supported");
        let events = backend.events();
        let group_count = if single_group { 1 } else { 2 };
        assert_eq!(event_count(&events, "source:"), 0, "{events:?}");
        assert_eq!(event_count(&events, "select:"), 0, "{events:?}");
        assert_eq!(event_count(&events, "transfer:"), group_count * 2, "{events:?}");
        assert_eq!(event_count(&events, "release_group:"), group_count, "{events:?}");
    }
}

#[test]
fn second_consumer_failures_release_chromosomes_before_source_and_groups() {
    for failure in [
        SharedFailure::SelectSecondGroup,
        SharedFailure::MissingSelection,
        SharedFailure::ComputeSecondGroup,
        SharedFailure::MaterializeSecondGroup,
    ] {
        let fixture = compressed_fixture(&["1"]);
        let backend = Arc::new(SharedBackend::new(failure));
        let error = execute_shared(shared_run_plan(&fixture), &backend, None)
            .expect_err("the failed second consumer must reject the run");
        if failure == SharedFailure::MissingSelection {
            assert!(
                matches!(error, crate::EngineRunError::Failure { message } if message.contains("Backend advertised shared-source support but did not select a batch"))
            );
        }
        let events = backend.events();
        assert_eq!(event_count(&events, "source:"), 1, "{failure:?}: {events:?}");
        assert_eq!(event_count(&events, "release_source:"), 1, "{failure:?}: {events:?}");
        assert_eq!(event_count(&events, "transfer:"), 0, "advertised support must not fall back: {events:?}");
        if matches!(failure, SharedFailure::ComputeSecondGroup | SharedFailure::MaterializeSecondGroup) {
            assert!(event_position(&events, "materialize:0:0") < event_position(&events, "release_source:0"));
        }
        assert!(
            events.iter().enumerate().all(|(position, event)| !event.starts_with("release_chromosome:")
                || position < event_position(&events, "release_source:0")),
            "{failure:?}: {events:?}"
        );
        assert_eq!(event_count(&events, "chromosome:"), event_count(&events, "release_chromosome:"));
        assert_released_groups(&events, 2);
    }
}

#[test]
fn second_selection_failure_joins_pending_materialization_before_source_release() {
    let fixture = compressed_fixture(&["1"]);
    let backend = Arc::new(SharedBackend::with_synchronization(
        SharedFailure::SelectSecondGroup,
        SharedSynchronizationMode::ReleaseWhenSecondSelectionFails,
    ));
    let error = execute_shared(shared_run_plan(&fixture), &backend, None)
        .expect_err("second selection fails while the first materialization remains pending");
    assert!(matches!(error, crate::EngineRunError::Failure { message } if message.contains("select_shared_source")));
    let events = backend.events();
    assert_eq!(event_count(&events, "select:"), 2, "{events:?}");
    assert_eq!(event_count(&events, "compute:"), 1, "{events:?}");
    assert_eq!(event_count(&events, "materialize:"), 1, "{events:?}");
    assert_eq!(event_count(&events, "release_source:"), 1, "{events:?}");
    let waiting = event_position(&events, "first_materialization_waiting");
    let rejected_selection = event_position(&events, "second_selection_with_pending_first");
    let abort_release = event_position(&events, &format!("release_chromosome:0:{}", 1_f64.to_bits()));
    let finished = event_position(&events, "first_materialization_finished");
    let source_release = event_position(&events, "release_source:0");
    assert!(waiting < rejected_selection && rejected_selection < finished, "{events:?}");
    assert!(finished < abort_release && abort_release < source_release, "{events:?}");
    assert_eq!(event_count(&events, "release_chromosome:"), 2, "{events:?}");
    assert_released_groups(&events, 2);
    for phenotype_name in ["trait-a", "trait-b"] {
        assert!(fixture.manifest(phenotype_name)["committed_chunks"].as_array().expect("commit array").is_empty());
    }
}

#[test]
fn both_groups_submit_before_waiting_for_first_materialization() {
    let fixture = compressed_fixture(&["1"]);
    let backend = Arc::new(SharedBackend::with_synchronization(
        SharedFailure::None,
        SharedSynchronizationMode::ReleaseWhenSecondComputeStarts,
    ));
    execute_shared(shared_run_plan(&fixture), &backend, None)
        .expect("second compute starts while the first materialization is held");
    let events = backend.events();
    assert_eq!(event_count(&events, "source:"), 1, "{events:?}");
    assert_eq!(event_count(&events, "select:"), 2, "{events:?}");
    assert_eq!(event_count(&events, "compute:"), 2, "{events:?}");
    assert_eq!(event_count(&events, "transfer:"), 0, "{events:?}");
    let waiting = event_position(&events, "first_materialization_waiting");
    let second_selection = event_position(&events, "second_selection_with_pending_first");
    let second_compute = event_position(&events, "second_compute_releases_first_materialization");
    let finished = event_position(&events, "first_materialization_finished");
    assert!(waiting < second_selection && second_selection < second_compute && second_compute < finished, "{events:?}");
    assert!(finished < event_position(&events, "release_source:0"), "{events:?}");
    assert_released_groups(&events, 2);
    for phenotype_name in ["trait-a", "trait-b"] {
        let manifest = fixture.manifest(phenotype_name);
        assert_eq!(manifest["status"], "completed");
        assert_eq!(manifest["committed_chunks"].as_array().expect("commit array").len(), 1);
    }
}

#[test]
fn failed_or_missing_shared_source_does_not_fall_back_after_admission() {
    for failure in [SharedFailure::PrepareSource, SharedFailure::MissingSource] {
        let fixture = compressed_fixture(&["1"]);
        let backend = Arc::new(SharedBackend::new(failure));
        let error = execute_shared(shared_run_plan(&fixture), &backend, None)
            .expect_err("the failed source preparation must reject the run");
        if failure == SharedFailure::MissingSource {
            assert!(
                matches!(error, crate::EngineRunError::Failure { message } if message.contains("Backend advertised shared-source support but did not prepare a source"))
            );
        }
        let events = backend.events();
        assert_eq!(event_count(&events, "source:"), 1, "{events:?}");
        assert_eq!(event_count(&events, "release_source:"), 0, "no source owner was returned: {events:?}");
        assert_eq!(event_count(&events, "select:"), 0, "{events:?}");
        assert_eq!(event_count(&events, "transfer:"), 0, "{events:?}");
        assert_released_groups(&events, 2);
    }
}

#[test]
fn interruption_between_consumers_flushes_first_output_and_releases_device_owners() {
    let fixture = compressed_fixture(&["1"]);
    let backend = Arc::new(SharedBackend::with_synchronization(
        SharedFailure::None,
        SharedSynchronizationMode::ReleaseWhenSecondComputeStarts,
    ));
    let result = execute_shared(shared_run_plan(&fixture), &backend, Some(SharedInterruption::AfterMaterialization(1)));
    assert!(matches!(result, Err(crate::EngineRunError::Interrupted(TestBackendError("interrupt")))));
    let events = backend.events();
    assert_eq!(event_count(&events, "select:"), 2, "{events:?}");
    assert_eq!(event_count(&events, "release_source:"), 1, "{events:?}");
    assert!(
        events.iter().enumerate().all(|(position, event)| !event.starts_with("release_chromosome:")
            || position < event_position(&events, "release_source:0")),
        "{events:?}"
    );
    assert_released_groups(&events, 2);
    assert_eq!(fixture.manifest("trait-a")["committed_chunks"].as_array().expect("commit array").len(), 1);
    assert!(fixture.manifest("trait-b")["committed_chunks"].as_array().expect("commit array").is_empty());

    let resumed_backend = Arc::new(SharedBackend::new(SharedFailure::None));
    let mut plan = shared_run_plan(&fixture);
    plan.output.resume = true;
    execute_shared(plan, &resumed_backend, None).expect("only the missing group resumes");
    let resumed_events = resumed_backend.events();
    assert_eq!(event_count(&resumed_events, "source:"), 0, "{resumed_events:?}");
    assert_eq!(event_count(&resumed_events, "transfer:"), 1, "{resumed_events:?}");
    for phenotype_name in ["trait-a", "trait-b"] {
        assert_eq!(fixture.manifest(phenotype_name)["status"], "completed");
    }
}

#[test]
fn chromosome_boundary_interruption_preserves_accepted_output_and_stops_before_next_input() {
    for group_count in [1, 2] {
        for after_prepare in [false, true] {
            let fixture = compressed_fixture(&["1", "2"]);
            let mut plan = shared_run_plan(&fixture);
            plan.phenotype_runs.truncate(group_count);
            let backend = Arc::new(SharedBackend::new(SharedFailure::None));
            // Interrupt after the first release or the last preparation. Neither
            // case can be masked by a check between active groups.
            let event = if after_prepare {
                format!("chromosome:{}:{}", group_count - 1, 2_f64.to_bits())
            } else {
                format!("release_chromosome:0:{}", 1_f64.to_bits())
            };
            let result = execute_shared(plan, &backend, Some(SharedInterruption::AfterEvent(event)));
            assert!(matches!(result, Err(crate::EngineRunError::Interrupted(TestBackendError("interrupt")))));
            let events = backend.events();
            let prepared = if after_prepare { 2 * group_count } else { group_count };
            assert_eq!(event_count(&events, "chromosome:"), prepared, "{events:?}");
            assert_eq!(event_count(&events, "release_chromosome:"), prepared, "{events:?}");
            assert_eq!(event_count(&events, "source:"), usize::from(group_count == 2), "{events:?}");
            assert_eq!(event_count(&events, "transfer:"), usize::from(group_count == 1), "{events:?}");
            assert_eq!(event_count(&events, "compute:"), group_count, "{events:?}");
            assert_released_groups(&events, group_count);
            for phenotype in &["trait-a", "trait-b"][..group_count] {
                assert_eq!(fixture.manifest(phenotype)["committed_chunks"].as_array().expect("commit array").len(), 1);
            }

            let mut resume = shared_run_plan(&fixture);
            resume.phenotype_runs.truncate(group_count);
            resume.output.resume = true;
            let resumed_backend = Arc::new(SharedBackend::new(SharedFailure::None));
            execute_shared(resume, &resumed_backend, None).expect("resume the second chromosome");
            let resumed = resumed_backend.events();
            assert_eq!(event_count(&resumed, "compute:"), group_count, "{resumed:?}");
            for identifier in 0..group_count {
                assert!(resumed.contains(&format!("compute:{identifier}:1")), "{resumed:?}");
            }
        }
    }
}

#[test]
fn shared_delivery_detects_source_replacement_before_success() {
    let fixture = compressed_fixture(&["1", "1"]);
    let backend = Arc::new(SharedBackend {
        source_mutation_path: Some(fixture.directory.join("input.bgen")),
        ..SharedBackend::new(SharedFailure::None)
    });
    let result = execute_shared(shared_run_plan(&fixture), &backend, None);
    assert!(matches!(result, Err(crate::EngineRunError::Failure { .. })), "source replacement must reject the run");
    let events = backend.events();
    assert!(event_count(&events, "source:") > 0, "{events:?}");
    assert_eq!(event_count(&events, "source:"), event_count(&events, "release_source:"), "{events:?}");
    assert_released_groups(&events, 2);
    for phenotype_name in ["trait-a", "trait-b"] {
        assert_ne!(fixture.manifest(phenotype_name)["status"], "completed");
    }
}

fn seed_committed_chunks(plan: g_plan::RunPlan, committed_chunks: &[&[usize]]) {
    seed_format(plan, committed_chunks, g_plan::GpuGenotypeFormat::Packed8);
}

struct SeedOutput {
    reader: g_genotype::BgenReaderCore,
    manager: g_output::OutputManager,
    phenotype_names: Vec<String>,
}

fn prepare_seed_output(plan: g_plan::RunPlan, format: g_plan::GpuGenotypeFormat) -> SeedOutput {
    let plan = Arc::new(plan);
    let reader = g_genotype::BgenReaderCore::open(std::path::Path::new(&plan.input.bgen_path))
        .expect("compressed source opens for resume seeding");
    let phenotype_names =
        plan.phenotype_runs.iter().map(|phenotype| phenotype.phenotype_name.clone()).collect::<Vec<_>>();
    let sample_identifiers = g_input::load_sample_identifier_data_from_sample_file(
        std::path::Path::new(&plan.input.sample_path),
        reader.sample_count(),
    )
    .expect("fixture sample identifiers load");
    let prediction_paths = g_input::resolve_prediction_loco_paths(
        std::path::Path::new(&plan.input.prediction_list_path),
        &phenotype_names,
    )
    .expect("fixture prediction catalog resolves");
    let groups = g_input::load_aligned_phenotype_groups(&g_input::PhenotypeGroupLoadRequest {
        sample_identifiers: &sample_identifiers,
        phenotype_path: &plan.input.phenotype_path,
        prediction_loco_paths: &prediction_paths,
        phenotype_names: &phenotype_names,
        covariate_path: None,
        covariate_names: None,
        is_binary_trait: false,
        sample_mode: plan.compute.multi_phenotype_sample_mode,
    })
    .expect("fixture groups align before seeding");
    let prediction_fingerprints: Arc<[g_output::PredictionLocoFileFingerprint]> =
        build_prediction_loco_file_fingerprints_with_cache(
            &prediction_paths,
            &mut ManifestFileFingerprintCache::default(),
        )
        .expect("fixture prediction files are fingerprinted")
        .into();
    let output_plan = RuntimeOutputPlan {
        info_union_fingerprint: None,
        variant_count: reader.variant_count(),
        resolved_gpu_genotype_format: format,
        bgen_source_identity: Arc::new(reader.source_identity().clone()),
    };
    let initializations = groups
        .iter()
        .flat_map(|group| {
            build_runtime_output_initializations(
                &RuntimeOutputGroupInput {
                    phenotype_group: &group.phenotype_group,
                    covariate_names: &group.covariate_names,
                    sample_count: group.sample_indices.len(),
                },
                &output_plan,
                &prediction_fingerprints,
            )
            .expect("seeding uses real runtime output headers")
        })
        .collect();
    let mut manager = g_output::OutputManager::open(plan, String::new()).expect("seeding opens output lifecycle");
    let chunk_ranges = (0..reader.variant_count()).map(|start| start..start + 1).collect::<Vec<_>>();
    manager.initialize(initializations, &chunk_ranges, false).expect("seeding initializes every planned chunk");
    SeedOutput { reader, manager, phenotype_names }
}

fn seed_format(plan: g_plan::RunPlan, committed_chunks: &[&[usize]], format: g_plan::GpuGenotypeFormat) {
    let SeedOutput { reader, manager, phenotype_names } = prepare_seed_output(plan, format);
    assert_eq!(phenotype_names.len(), committed_chunks.len());
    for (phenotype_name, chunks) in phenotype_names.iter().zip(committed_chunks) {
        let delivery = manager
            .delivery_state_for_phenotypes(std::slice::from_ref(phenotype_name))
            .expect("seeding selects an existing writer");
        for &variant_start_index in *chunks {
            let metadata = reader
                .variant_metadata_slice(variant_start_index, variant_start_index + 1)
                .expect("seeding retains actual chromosome metadata");
            crate::output_write::write_host_association_batch(
                None,
                &delivery.writer_sessions,
                None,
                variant_start_index,
                NativeVariantMetadataHandle::try_new(&metadata).expect("fixture metadata is valid"),
                CompletedGenotypeStatistics::Fresh { statistics: build_output_statistics(1), output_columns: None },
                Regenie2StatisticBatch::Linear(g_output::StatisticColumns {
                    trait_count: 1,
                    variant_count: 1,
                    beta: vec![1.0],
                    standard_error: vec![1.0],
                    chi_squared: vec![2.0],
                    log10_p_value: vec![3.0],
                    correction_code: None,
                }),
            )
            .expect("seeded chunk is accepted by the real writer");
        }
    }
    manager.finish_interrupted("SIGINT").expect("seeded chunks flush with valid resume provenance");
}

#[test]
fn asymmetric_resume_preserves_skipped_chromosome_state_and_reentry() {
    let fixture = compressed_fixture(&["1", "2", "1"]);
    seed_committed_chunks(shared_run_plan(&fixture), &[&[1], &[]]);
    let mut plan = shared_run_plan(&fixture);
    plan.output.resume = true;
    let backend = Arc::new(SharedBackend::new(SharedFailure::None));
    execute_shared(plan, &backend, None).expect("overlapping resumed groups complete");
    let events = backend.events();
    assert_eq!(event_count(&events, "source:"), 2, "{events:?}");
    assert_eq!(event_count(&events, "select:"), 4, "{events:?}");
    assert_eq!(event_count(&events, "transfer:"), 1, "{events:?}");
    assert_eq!(event_count(&events, "compute:"), 5, "{events:?}");
    assert!(events.contains(&"transfer:1:1".to_string()), "{events:?}");
    let chromosome_one = 1_f64.to_bits();
    let chromosome_two = 2_f64.to_bits();
    assert_eq!(
        event_count(&events, &format!("chromosome:0:{chromosome_one}")),
        1,
        "group zero must keep its chromosome state across its skipped chunk: {events:?}"
    );
    assert_eq!(event_count(&events, &format!("chromosome:0:{chromosome_two}")), 0, "{events:?}");
    assert_eq!(
        event_count(&events, &format!("chromosome:1:{chromosome_one}")),
        2,
        "group one must reload chromosome one after chromosome two: {events:?}"
    );
    assert_eq!(event_count(&events, &format!("chromosome:1:{chromosome_two}")), 1, "{events:?}");
    assert_eq!(event_count(&events, "release_chromosome:0:"), 1, "{events:?}");
    assert_eq!(event_count(&events, "release_chromosome:1:"), 3, "{events:?}");
    assert_released_groups(&events, 2);
    for phenotype_name in ["trait-a", "trait-b"] {
        let manifest = fixture.manifest(phenotype_name);
        assert_eq!(manifest["status"], "completed");
        let identifiers = manifest["committed_chunks"]
            .as_array()
            .expect("commit array")
            .iter()
            .map(|chunk| chunk["chunk_identifier"].as_u64().expect("positive chunk identifier"))
            .collect::<BTreeSet<_>>();
        assert_eq!(identifiers, BTreeSet::from([0, 1, 2]));
    }
}

#[test]
fn disjoint_resume_uses_each_groups_original_pending_chunks() {
    let fixture = compressed_fixture(&["1", "2", "1"]);
    seed_committed_chunks(shared_run_plan(&fixture), &[&[1], &[0, 2]]);
    let mut plan = shared_run_plan(&fixture);
    plan.output.resume = true;
    let backend = Arc::new(SharedBackend::new(SharedFailure::None));
    execute_shared(plan, &backend, None).expect("disjoint resumed groups complete");
    let events = backend.events();
    assert_eq!(event_count(&events, "source:"), 0, "{events:?}");
    assert_eq!(event_count(&events, "select:"), 0, "{events:?}");
    let transfers =
        events.iter().filter(|event| event.starts_with("transfer:")).map(String::as_str).collect::<Vec<_>>();
    assert_eq!(transfers, ["transfer:0:0", "transfer:0:2", "transfer:1:1"]);
    assert_eq!(event_count(&events, "release_group:"), 2, "{events:?}");
    for phenotype_name in ["trait-a", "trait-b"] {
        assert_eq!(fixture.manifest(phenotype_name)["status"], "completed");
    }
}

fn three_trait_fixture() -> RunPreparationFixture {
    let fixture = compressed_fixture(&["1", "1", "1"]);
    fixture.write(
        "phenotypes.tsv",
        "FID\tIID\ttrait-a\ttrait-a2\ttrait-b\nfamily-1\tindividual-1\t1\t2\tNA\nfamily-2\tindividual-2\t2\t1\t1\nfamily-3\tindividual-3\t1\t3\t2\nfamily-4\tindividual-4\tNA\tNA\t1\n",
    );
    fixture
        .write("predictions.list", "trait-a predictions.loco\ntrait-a2 predictions.loco\ntrait-b predictions.loco\n");
    fixture
}

fn three_trait_run_plan(fixture: &RunPreparationFixture) -> g_plan::RunPlan {
    let mut plan = shared_run_plan(fixture);
    plan.phenotype_runs = ["trait-a", "trait-a2", "trait-b"]
        .into_iter()
        .map(|name| g_plan::PhenotypeRunPlan {
            phenotype_name: name.to_string(),
            output_directory_name: format!("{name}.run"),
        })
        .collect();
    plan
}

fn preserved_seeded_parts(fixture: &RunPreparationFixture) -> Vec<PreservedPart> {
    ["trait-a", "trait-a2"]
        .into_iter()
        .map(|phenotype_name| {
            let manifest = fixture.manifest(phenotype_name);
            let commits = manifest["committed_chunks"].as_array().expect("seeded commit array");
            assert_eq!(commits.len(), 1);
            let file_name = commits[0]["chunk_file_name"].as_str().expect("seeded part file name");
            let path = fixture.directory.join("output").join(format!("{phenotype_name}.run/parts")).join(file_name);
            let bytes = std::fs::read(&path).expect("seeded part is readable before resume");
            PreservedPart { path, bytes }
        })
        .collect()
}

#[test]
fn packed8_columns_require_valid_summaries_and_fresh_trait_results() {
    let fixture = three_trait_fixture();
    let SeedOutput { reader, manager, phenotype_names } =
        prepare_seed_output(three_trait_run_plan(&fixture), g_plan::GpuGenotypeFormat::Packed8);
    let delivery = manager.delivery_state_for_phenotypes(&phenotype_names[..2]).expect("same sample selection");
    let columns = Arc::new(std::sync::OnceLock::new());
    let fresh = |status| {
        CompletedGenotypeStatistics::try_from(MaterializedGenotypeStatistics::Packed8Raw {
            statistics: g_genotype::Packed8RawStatistics {
                dosage_sums: vec![255],
                dosage_square_sums: vec![65_025],
                statuses: vec![status],
                selected_sample_count: 3,
            },
            output_columns: Some(Arc::clone(&columns)),
        })
    };
    let write = |statistics, active_trait, beta| {
        let metadata = reader.variant_metadata_slice(0, 1).expect("valid metadata slice");
        crate::output_write::write_host_association_batch(
            None,
            &delivery.writer_sessions,
            Some(&[active_trait]),
            0,
            NativeVariantMetadataHandle::try_new(&metadata).expect("valid metadata"),
            statistics,
            Regenie2StatisticBatch::Linear(g_output::StatisticColumns {
                trait_count: 1,
                variant_count: 1,
                beta,
                standard_error: vec![1.0],
                chi_squared: vec![2.0],
                log10_p_value: vec![3.0],
                correction_code: None,
            }),
        )
    };
    assert!(fresh(1).is_err());
    assert!(write(fresh(0).expect("valid summaries"), 0, vec![]).is_err());
    assert!(columns.get().is_none());
    write(fresh(0).expect("valid summaries"), 0, vec![1.0]).expect("first trait is written");

    let cached = || {
        let handle = columns.get().expect("successful write published the columns").clone();
        CompletedGenotypeStatistics::try_from(MaterializedGenotypeStatistics::Cached(handle)).expect("cached columns")
    };
    assert!(write(cached(), 1, vec![]).is_err());
    assert!(write(cached(), 2, vec![2.0]).is_err());
    write(cached(), 1, vec![2.0]).expect("second trait uses its own association result");
    manager.finish_interrupted("SIGINT").expect("both selected traits flush");
    for phenotype in &phenotype_names[..2] {
        assert_eq!(fixture.manifest(phenotype)["committed_chunks"].as_array().expect("commits").len(), 1);
    }
    assert!(fixture.manifest("trait-b")["committed_chunks"].as_array().expect("commits").is_empty());
}

#[test]
fn tiled_resume_selects_remaining_traits_and_preserves_committed_parts() {
    let fixture = three_trait_fixture();
    seed_committed_chunks(three_trait_run_plan(&fixture), &[&[0], &[1], &[]]);
    let preserved_parts = preserved_seeded_parts(&fixture);
    let mut plan = three_trait_run_plan(&fixture);
    plan.output.resume = true;
    let backend = Arc::new(SharedBackend::new(SharedFailure::None));
    let artifacts = execute_shared(plan, &backend, None).expect("partial traits resume through shared sources");
    assert_eq!(artifacts.len(), 3);
    let events = backend.events();
    assert_eq!(event_count(&events, "group:"), 2, "A and A2 must share a sample group: {events:?}");
    assert_eq!(event_count(&events, "source:"), 3, "{events:?}");
    assert_eq!(event_count(&events, "select:"), 6, "{events:?}");
    assert_eq!(
        event_count(&events, "transfer:"),
        0,
        "all consumers must use pretransferred shared selections: {events:?}"
    );
    assert_eq!(event_count(&events, "release_source:"), 3, "{events:?}");
    assert_released_groups(&events, 2);
    let materializations = backend.materializations.lock().expect("materialization observations remain available");
    assert_eq!(materializations.len(), 6);
    let grouped = materializations.iter().filter(|observation| observation.group_identifier == 0).collect::<Vec<_>>();
    assert_eq!(
        grouped,
        [
            &SharedMaterialization {
                group_identifier: 0,
                variant_start_index: 0,
                trait_count: 2,
                active_trait_indices: Some(vec![1])
            },
            &SharedMaterialization {
                group_identifier: 0,
                variant_start_index: 1,
                trait_count: 2,
                active_trait_indices: Some(vec![0])
            },
            &SharedMaterialization {
                group_identifier: 0,
                variant_start_index: 2,
                trait_count: 2,
                active_trait_indices: None
            },
        ]
    );
    let ungrouped = materializations.iter().filter(|observation| observation.group_identifier == 1).collect::<Vec<_>>();
    assert_eq!(ungrouped.len(), 3);
    for (variant_start_index, observation) in ungrouped.iter().enumerate() {
        assert_eq!(observation.variant_start_index, variant_start_index);
        assert_eq!(observation.trait_count, 1);
        assert_eq!(observation.active_trait_indices, None);
    }
    for preserved in preserved_parts {
        assert_eq!(std::fs::read(&preserved.path).expect("seeded part survives resume"), preserved.bytes);
    }
    for phenotype_name in ["trait-a", "trait-a2", "trait-b"] {
        let manifest = fixture.manifest(phenotype_name);
        assert_eq!(manifest["status"], "completed");
        let commits = manifest["committed_chunks"].as_array().expect("completed commit array");
        assert_eq!(commits.len(), 3);
        let identifiers = commits
            .iter()
            .map(|chunk| chunk["chunk_identifier"].as_u64().expect("positive chunk identifier"))
            .collect::<BTreeSet<_>>();
        assert_eq!(identifiers, BTreeSet::from([0, 1, 2]));
    }
}

#[test]
fn mixed_delivery_selects_whole_chunks_with_per_group_statistics_and_a_padded_tail() {
    let fixture = compressed_fixture_with_missing(&["1"; 5], &[0, 4]);
    let mut plan = shared_run_plan(&fixture);
    plan.compute.mixed_genotype_delivery = true;
    plan.chunk_size = 2;
    let backend = Arc::new(SharedBackend { allow_dosage: true, ..SharedBackend::new(SharedFailure::None) });
    execute_shared(plan, &backend, None).expect("mixed groups complete");
    let events = backend.events();
    assert_eq!(event_count(&events, "source:"), 0, "{events:?}");
    assert_eq!(event_count(&events, "host_only:"), 0, "{events:?}");
    for (identifier, phenotype, observed) in [(0, "trait-a", 2), (1, "trait-b", 3)] {
        let first = event_position(&events, &format!("dosage:{identifier}:0:[{observed}, 3]"));
        let middle = event_position(&events, &format!("transfer:{identifier}:2"));
        let tail = event_position(&events, &format!("dosage:{identifier}:4:[{observed}]"));
        assert!(first < middle && middle < tail);
        let manifest = fixture.manifest(phenotype);
        assert_eq!(manifest["status"], "completed");
        assert_eq!(manifest["execution_plan"]["association_backend"]["kind"], "jax_mixed");
        assert_eq!(manifest["execution_plan"]["association_backend"]["genotype_format"], "mixed");
        assert_eq!(manifest["committed_chunks"].as_array().unwrap().len(), 3);
    }
}

#[test]
fn mixed_resume_preserves_the_full_plan_when_only_one_payload_kind_is_pending_per_group() {
    let fixture = compressed_fixture_with_missing(&["1"; 2], &[0]);
    let mut plan = shared_run_plan(&fixture);
    plan.compute.mixed_genotype_delivery = true;
    seed_format(plan, &[&[0], &[1]], g_plan::GpuGenotypeFormat::Mixed);
    let mut plan = shared_run_plan(&fixture);
    plan.output.resume = true;
    let backend = Arc::new(SharedBackend { allow_dosage: true, ..SharedBackend::new(SharedFailure::None) });
    let error = execute_shared(plan, &backend, None).expect_err("resume must explicitly allow mixed delivery");
    assert!(matches!(error, crate::EngineRunError::Failure { message } if message.contains("mixed_genotype_delivery")));
    assert!(backend.events().is_empty());
    let mut plan = shared_run_plan(&fixture);
    plan.output.resume = true;
    plan.compute.mixed_genotype_delivery = true;
    execute_shared(plan, &backend, None).expect("resumed mixed groups complete");
    let events = backend.events();
    assert_eq!(event_count(&events, "host_only:"), 1, "{events:?}");
    assert!(events.contains(&"transfer:0:1".to_string()), "{events:?}");
    assert!(events.contains(&"dosage:1:0:[3]".to_string()), "{events:?}");
    assert_eq!(event_count(&events, "compute:"), 2, "{events:?}");
}

#[test]
fn mixed_delivery_preserves_dosage_by_default_on_resume_and_without_an_eligible_chunk() {
    for (enabled, resume, chunk_size) in [(false, false, 1), (true, true, 1), (true, false, 2)] {
        let fixture = compressed_fixture_with_missing(&["1"; 2], &[0]);
        let mut plan = shared_run_plan(&fixture);
        if resume {
            seed_format(shared_run_plan(&fixture), &[&[0], &[0]], g_plan::GpuGenotypeFormat::Dosage);
        }
        plan.output.resume = resume;
        plan.chunk_size = chunk_size;
        plan.compute.mixed_genotype_delivery = enabled;
        let backend = Arc::new(SharedBackend { allow_dosage: true, ..SharedBackend::new(SharedFailure::None) });
        execute_shared(plan, &backend, None).expect("dosage-only groups complete");
        let events = backend.events();
        assert_eq!(event_count(&events, "host_only:"), 2, "{events:?}");
        assert_eq!(event_count(&events, "transfer:"), 0, "{events:?}");
        assert_eq!(fixture.manifest("trait-a")["execution_plan"]["association_backend"]["genotype_format"], "dosage");
    }
}

#[test]
fn mixed_opt_in_preserves_cpu_dosage_and_allows_both_gpu_binary_modes() {
    for device in [g_plan::Device::Cpu, g_plan::Device::Gpu] {
        for correction in [g_plan::BinaryFallbackMethod::ScoreOnly, g_plan::BinaryFallbackMethod::FirthApproximate] {
            let fixture = compressed_fixture_with_missing(&["22"; 3], &[1]);
            let mut plan = fixture.run_plan();
            plan.compute.device = device;
            plan.compute.mixed_genotype_delivery = true;
            plan.correction.method = correction;
            let prepared = crate::run::RunEngine::open(plan, String::new()).unwrap().prepare(None).unwrap();
            let expected = match device {
                g_plan::Device::Cpu => g_plan::GpuGenotypeFormat::Dosage,
                g_plan::Device::Gpu => g_plan::GpuGenotypeFormat::Mixed,
            };
            assert_eq!(prepared.resolved_gpu_genotype_format(), expected);
        }
    }
}

#[test]
fn mixed_opt_in_cannot_downgrade_a_packed8_manifest() {
    let fixture = compressed_fixture_with_missing(&["1"; 2], &[0]);
    seed_committed_chunks(shared_run_plan(&fixture), &[&[0], &[0]]);
    let mut plan = shared_run_plan(&fixture);
    plan.compute.mixed_genotype_delivery = true;
    plan.output.resume = true;
    let prepared = crate::run::RunEngine::open(plan, String::new()).unwrap().prepare(None);
    assert!(matches!(prepared, Err(RunPreparationError::ResumedPacked8Incompatible)));
}

fn three_mask_fixture() -> RunPreparationFixture {
    let fixture = compressed_fixture(&["1", "2", "1"]);
    fixture.write(
        "phenotypes.tsv",
        "FID\tIID\ttrait-a\ttrait-a2\ttrait-b\nfamily-1\tindividual-1\t1\t2\tNA\nfamily-2\tindividual-2\t2\tNA\t1\nfamily-3\tindividual-3\t1\t1\t2\nfamily-4\tindividual-4\tNA\t2\t1\n",
    );
    fixture
        .write("predictions.list", "trait-a predictions.loco\ntrait-a2 predictions.loco\ntrait-b predictions.loco\n");
    fixture
}

#[test]
fn three_distinct_masks_share_linear_input_and_stream_binary_input() {
    use g_plan::{AssociationMode, BinaryFallbackMethod};
    for (mode, correction) in [
        (AssociationMode::Regenie2Linear, BinaryFallbackMethod::ScoreOnly),
        (AssociationMode::Regenie2Binary, BinaryFallbackMethod::ScoreOnly),
        (AssociationMode::Regenie2Binary, BinaryFallbackMethod::FirthApproximate),
    ] {
        let fixture = three_mask_fixture();
        let mut plan = three_trait_run_plan(&fixture);
        plan.association_mode = mode;
        plan.correction.method = correction;
        let backend =
            Arc::new(SharedBackend { association_mode: mode, correction, ..SharedBackend::new(SharedFailure::None) });
        let artifacts = execute_shared(plan, &backend, None).expect("three distinct selections complete");
        assert_eq!(artifacts.len(), 3);
        let events = backend.events();
        let shared = mode == AssociationMode::Regenie2Linear;
        assert_eq!(event_count(&events, "source:"), if shared { 3 } else { 0 }, "{events:?}");
        assert_eq!(event_count(&events, "select:"), if shared { 9 } else { 0 }, "{events:?}");
        assert_eq!(event_count(&events, "transfer:"), if shared { 0 } else { 9 }, "{events:?}");
        assert_eq!(event_count(&events, "release_source:"), if shared { 3 } else { 0 }, "{events:?}");
        if shared {
            assert_released_groups(&events, 3);
        } else {
            assert_eq!(event_count(&events, "release_group:"), 3);
            for identifier in 0..2 {
                assert!(
                    event_position(&events, &format!("release_group:{identifier}"))
                        < event_position(&events, &format!("group:{}", identifier + 1))
                );
            }
        }
    }
}

#[test]
fn resume_reuses_pending_subsets_even_when_the_first_group_skips_a_chunk() {
    let fixture = three_mask_fixture();
    seed_committed_chunks(three_trait_run_plan(&fixture), &[&[0, 1], &[1], &[]]);
    let mut plan = three_trait_run_plan(&fixture);
    plan.output.resume = true;
    let backend = Arc::new(SharedBackend::new(SharedFailure::None));
    execute_shared(plan, &backend, None).expect("overlapping subsets resume");
    let events = backend.events();
    assert_eq!(event_count(&events, "source:"), 2, "{events:?}");
    assert_eq!(event_count(&events, "select:"), 5, "{events:?}");
    assert_eq!(event_count(&events, "transfer:"), 1, "{events:?}");
    assert!(events.contains(&"transfer:2:1".to_string()));
    assert_eq!(event_count(&events, "release_source:"), 2, "{events:?}");
    assert_released_groups(&events, 3);
    for phenotype_name in ["trait-a", "trait-a2", "trait-b"] {
        let manifest = fixture.manifest(phenotype_name);
        assert_eq!(manifest["status"], "completed");
        assert_eq!(manifest["committed_chunks"].as_array().expect("commit array").len(), 3);
    }
}

#[test]
fn completed_mask_skips_device_preparation_when_other_masks_overlap() {
    let fixture = three_mask_fixture();
    seed_committed_chunks(three_trait_run_plan(&fixture), &[&[0, 1, 2], &[], &[]]);
    let mut plan = three_trait_run_plan(&fixture);
    plan.output.resume = true;
    let backend = Arc::new(SharedBackend::new(SharedFailure::None));
    execute_shared(plan, &backend, None).expect("resume with one complete mask");
    let events = backend.events();
    assert_eq!(event_count(&events, "group:"), 2, "{events:?}");
    assert_eq!(event_count(&events, "release_group:"), 2);
    assert!(event_position(&events, "release_group:0") < event_position(&events, "group:1"));
    for phenotype_name in ["trait-a", "trait-a2", "trait-b"] {
        let manifest = fixture.manifest(phenotype_name);
        assert_eq!(manifest["status"], "completed");
        assert_eq!(manifest["committed_chunks"].as_array().expect("commit array").len(), 3);
    }
}
