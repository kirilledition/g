//! Association delivery execution independent of Python.

use std::sync::Arc;

use g_genotype::{BgenError, GenotypeBatch, GenotypeBatchPayload, GenotypeError};
use g_input::PredictionError;
use g_output::{NativeVariantMetadataHandle, OutputError};

use crate::association_scheduler::{
    AssociationBatchContext, AssociationBatchPipeline, CompletedAssociationBatch, ScheduledAssociationBatch,
    SchedulerError,
};
use crate::backend::{
    AssociationBackend, GenotypeDeliveryCapability, GenotypeTransferPreparation, GroupPreparationInput,
    SampleMajorCovariateMatrix, TraitMajorMatrix,
};
use crate::delivery::{AssociationDeliveryRequest, AssociationDeliverySettings, PreparedGenotypeInput};
use crate::genotype_buffer::homogeneous_chunk_chromosome;
use crate::null_logistic_policy::{
    NullLogisticNonconvergenceAction, NullLogisticPolicyError, plan_null_logistic_nonconvergence,
};
use crate::output_schedule::{
    ActiveTraitSelection, active_trait_selection_for_chunk, intersect_committed_chunk_identifier_sets,
};
use crate::output_write::write_host_association_batch;
use crate::progress::RunProgressError;

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct DeliveryWarning {
    pub(crate) chromosome: String,
    pub(crate) message: String,
    pub(crate) nonconverged_count: usize,
    pub(crate) total_fit_count: usize,
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct AssociationDeliveryReport {
    pub(crate) processed_chunk_count: usize,
    pub(crate) warnings: Vec<DeliveryWarning>,
}

enum PlannedGenotypeDelivery {
    Host,
    CompressedPacked8(Arc<g_genotype::CompressedPacked8BatchLayout>),
    Hardcalls(g_genotype::HardcallMatrix),
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum DeliveryError<BackendError, InterruptionError> {
    #[error("association backend failed during {stage}: {source}")]
    Backend {
        stage: &'static str,
        #[source]
        source: BackendError,
    },
    #[error(transparent)]
    Bgen(#[from] BgenError),
    #[error(transparent)]
    Genotype(#[from] GenotypeError),
    #[error(transparent)]
    Prediction(#[from] PredictionError),
    #[error(transparent)]
    Output(#[from] OutputError),
    #[error(transparent)]
    Progress(#[from] RunProgressError),
    #[error(transparent)]
    NullLogisticPolicy(#[from] NullLogisticPolicyError),
    #[error("association delivery was interrupted: {0}")]
    Interrupted(InterruptionError),
    #[error(transparent)]
    Scheduler(#[from] SchedulerError<BackendError>),
    #[error("invalid association delivery: {0}")]
    InvalidInput(String),
    #[error("binary null logistic model did not converge: {0}")]
    NullLogisticNonconvergence(String),
}

pub(crate) type DeliveryResult<Value, BackendError, InterruptionError> =
    Result<Value, DeliveryError<BackendError, InterruptionError>>;

/// Execute one aligned phenotype group through decode, compute, and output.
///
/// # Errors
///
/// Returns a typed error when input validation, interruption, BGEN delivery,
/// backend execution, scheduling, or output fails.
pub(crate) fn run_association_delivery<Backend, CheckInterruption, InterruptionError>(
    genotype_input: &PreparedGenotypeInput,
    backend: Option<&Arc<Backend>>,
    mut request: AssociationDeliveryRequest,
    mut check_interruption: CheckInterruption,
) -> DeliveryResult<AssociationDeliveryReport, Backend::Error, InterruptionError>
where
    Backend: AssociationBackend + 'static,
    CheckInterruption: FnMut() -> Result<(), InterruptionError>,
{
    validate_delivery_request::<Backend::Error, InterruptionError>(&request)?;
    let chunk_specs = plan_association_delivery(genotype_input, &mut request)?;
    run_planned_association_delivery(genotype_input, backend, request, chunk_specs, &mut check_interruption)
}

pub(crate) fn run_planned_association_delivery<Backend, CheckInterruption, InterruptionError>(
    genotype_input: &PreparedGenotypeInput,
    backend: Option<&Arc<Backend>>,
    mut request: AssociationDeliveryRequest,
    chunk_specs: Vec<g_genotype::ChunkSpec>,
    check_interruption: &mut CheckInterruption,
) -> DeliveryResult<AssociationDeliveryReport, Backend::Error, InterruptionError>
where
    Backend: AssociationBackend + 'static,
    CheckInterruption: FnMut() -> Result<(), InterruptionError>,
{
    if chunk_specs.is_empty() {
        check_interruption().map_err(DeliveryError::Interrupted)?;
        return Ok(AssociationDeliveryReport { processed_chunk_count: 0, warnings: Vec::new() });
    }
    let backend = backend.ok_or_else(|| {
        DeliveryError::InvalidInput("Pending association chunks require an initialized backend.".to_string())
    })?;
    let mut read_session = genotype_input.reader.read_session(&request.group.sample_indices)?;
    if request.settings.gpu_genotype_format == g_plan::GpuGenotypeFormat::Dosage
        && !request.settings.statistics_policy.retain_imputed_dosage_square_sum
        && backend.supports_binary_dosage_storage()
    {
        read_session = read_session.with_binary_dosage_storage();
    }
    let delivery_result = run_prepared_association_delivery(
        genotype_input,
        &read_session,
        backend,
        &mut request,
        chunk_specs,
        check_interruption,
    );
    let source_result = read_session.finish().map_err(DeliveryError::Bgen);
    match delivery_result {
        Err(error) => Err(error),
        Ok(report) => source_result.map(|()| report),
    }
}

fn run_prepared_association_delivery<Backend, CheckInterruption, InterruptionError>(
    genotype_input: &PreparedGenotypeInput,
    read_session: &g_genotype::BgenReadSession<'_>,
    backend: &Arc<Backend>,
    request: &mut AssociationDeliveryRequest,
    chunk_specs: Vec<g_genotype::ChunkSpec>,
    check_interruption: &mut CheckInterruption,
) -> DeliveryResult<AssociationDeliveryReport, Backend::Error, InterruptionError>
where
    Backend: AssociationBackend + 'static,
    CheckInterruption: FnMut() -> Result<(), InterruptionError>,
{
    let genotype_delivery =
        plan_genotype_delivery(genotype_input, read_session, backend.as_ref(), &request.settings, &chunk_specs)?;
    let genotype_transfer = match &genotype_delivery {
        PlannedGenotypeDelivery::Host | PlannedGenotypeDelivery::Hardcalls(_) => GenotypeTransferPreparation::Host,
        PlannedGenotypeDelivery::CompressedPacked8(_) => {
            GenotypeTransferPreparation::CompressedPacked8(read_session.compressed_packed8_transfer().clone())
        }
    };
    let group_state = backend
        .prepare_group(group_preparation_input(&mut request.group, genotype_transfer))
        .map_err(|source| DeliveryError::Backend { stage: "prepare_group", source })?;
    let delivery_result: DeliveryResult<AssociationDeliveryReport, Backend::Error, InterruptionError> = (|| {
        let mut pipeline = AssociationBatchPipeline::new(Arc::clone(backend), &group_state)?;
        let mut current_chromosome = None;
        let mut processed_chunk_count = 0_usize;
        let mut warnings = Vec::new();
        let compute_variant_count = genotype_input.chunk_size.min(genotype_input.reader.variant_count());

        for chunk_spec in chunk_specs {
            check_interruption().map_err(DeliveryError::Interrupted)?;
            let variant_count = chunk_spec
                .variant_stop_index
                .checked_sub(chunk_spec.variant_start_index)
                .ok_or_else(|| DeliveryError::InvalidInput("BGEN chunk stop precedes its start.".to_string()))?;
            let metadata = genotype_input
                .reader
                .variant_metadata_slice(chunk_spec.variant_start_index, chunk_spec.variant_stop_index)?;
            let chromosome = homogeneous_chunk_chromosome(&metadata, variant_count)?;
            if current_chromosome.as_deref() != Some(chromosome.as_ref()) {
                drain_pending_batches(&mut pipeline, &request.settings)?;
                pipeline.release_chromosome()?;
                check_interruption().map_err(DeliveryError::Interrupted)?;
                let chromosome_state = prepare_chromosome_state(
                    backend.as_ref(),
                    &group_state,
                    &mut request.group,
                    &request.settings,
                    &chromosome,
                    &mut warnings,
                )?;
                pipeline.prepare_chromosome(chromosome_state)?;
                check_interruption().map_err(DeliveryError::Interrupted)?;
                current_chromosome = Some(chromosome);
            }

            let active_trait_selection = active_trait_selection_for_chunk(
                request.settings.writer_sessions.len(),
                chunk_spec.variant_start_index,
                &request.settings.committed_chunk_identifier_sets,
            )
            .map_err(DeliveryError::InvalidInput)?;
            if matches!(&active_trait_selection, ActiveTraitSelection::Indices(indices) if indices.is_empty()) {
                return Err(DeliveryError::InvalidInput(
                    "planned a chunk already committed by every output writer".to_string(),
                ));
            }
            let variants = chunk_spec.variant_start_index..chunk_spec.variant_stop_index;
            let chunk_delivery = genotype_delivery.for_range(genotype_input, &request.settings, variants.clone());
            let metadata = NativeVariantMetadataHandle::try_new(&metadata)?;
            if let PlannedGenotypeDelivery::CompressedPacked8(layout) = chunk_delivery
                && let Some(generation) = genotype_input.reader.verified_index_generation()
                && let Some(input) = backend
                    .reuse_compressed_batch(
                        &group_state,
                        generation,
                        variants.clone(),
                        compute_variant_count,
                        layout.slab_byte_count(),
                    )
                    .map_err(|source| DeliveryError::Backend { stage: "reuse_compressed_batch", source })?
            {
                // A resident input still follows normal ordering, output and backpressure.
                while let Some(completed) = pipeline.wait_for_capacity_or_result()? {
                    write_completed_batch(completed, &request.settings)?;
                }
                let context = AssociationBatchContext {
                    variant_start_index: variants.start,
                    metadata,
                    active_trait_selection,
                    posterior_info: None,
                };
                pipeline.enqueue_pretransferred(context, input, compute_variant_count)?;
            } else {
                let scheduled_batch = chunk_delivery.read_batch(
                    read_session,
                    variants,
                    compute_variant_count,
                    request,
                    metadata,
                    active_trait_selection,
                )?;
                submit_batch(&mut pipeline, scheduled_batch, &request.settings)?;
            }
            processed_chunk_count += 1;
            drain_available_batches(&mut pipeline, &request.settings)?;
        }

        finish_and_drain_pipeline(&mut pipeline, &request.settings)?;
        check_interruption().map_err(DeliveryError::Interrupted)?;
        Ok(AssociationDeliveryReport { processed_chunk_count, warnings })
    })();
    backend.release_group(group_state);
    delivery_result
}

impl PlannedGenotypeDelivery {
    fn for_range(
        &self,
        genotype_input: &PreparedGenotypeInput,
        settings: &AssociationDeliverySettings,
        variants: std::ops::Range<usize>,
    ) -> &Self {
        if settings.gpu_genotype_format == g_plan::GpuGenotypeFormat::Mixed
            && !genotype_input.reader.supports_compressed_packed8(variants)
        {
            &Self::Host
        } else {
            self
        }
    }

    fn read_batch(
        &self,
        read_session: &g_genotype::BgenReadSession<'_>,
        variants: std::ops::Range<usize>,
        compute_variant_count: usize,
        request: &AssociationDeliveryRequest,
        metadata: NativeVariantMetadataHandle,
        active_trait_selection: ActiveTraitSelection,
    ) -> Result<ScheduledAssociationBatch, BgenError> {
        let sample_count = request.group.sample_indices.len();
        // Keep posterior scores with their logical rows across asynchronous
        // submission and backpressure. Compute padding has no output identity.
        if let Some(filter) = &request.settings.info_filter {
            if !matches!(self, Self::Host) || request.settings.gpu_genotype_format != g_plan::GpuGenotypeFormat::Dosage
            {
                return Err(BgenError::UnsupportedFormat("Posterior INFO requires CPU dosage delivery.".to_string()));
            }
            let decoded = read_session.decode_dosage_batch_with_info(
                variants,
                compute_variant_count,
                request.settings.statistics_policy,
                filter.union.as_deref(),
            )?;
            return Ok(ScheduledAssociationBatch {
                genotypes: decoded.genotypes,
                metadata,
                active_trait_selection,
                posterior_info: Some(decoded.info),
            });
        }
        let genotypes = match self {
            Self::Host => read_session.decode_variant_major_batch(
                variants.start,
                variants.end,
                compute_variant_count,
                request.settings.gpu_genotype_format == g_plan::GpuGenotypeFormat::Packed8,
                request.settings.statistics_policy,
            )?,
            Self::Hardcalls(matrix) => GenotypeBatch {
                variant_start_index: variants.start,
                logical_variant_count: variants.len(),
                compute_variant_count,
                sample_count,
                payload: GenotypeBatchPayload::Hardcalls(matrix.clone()),
            },
            Self::CompressedPacked8(layout) => GenotypeBatch {
                variant_start_index: variants.start,
                logical_variant_count: variants.len(),
                compute_variant_count,
                sample_count,
                payload: GenotypeBatchPayload::CompressedPacked8(read_session.pack_compressed_packed8_batch(
                    layout,
                    variants.start,
                    variants.end,
                )?),
            },
        };
        debug_assert_eq!(genotypes.sample_count, sample_count);
        Ok(ScheduledAssociationBatch { genotypes, metadata, active_trait_selection, posterior_info: None })
    }
}

fn plan_genotype_delivery<Backend, InterruptionError>(
    genotype_input: &PreparedGenotypeInput,
    read_session: &g_genotype::BgenReadSession<'_>,
    backend: &Backend,
    settings: &AssociationDeliverySettings,
    chunk_specs: &[g_genotype::ChunkSpec],
) -> DeliveryResult<PlannedGenotypeDelivery, Backend::Error, InterruptionError>
where
    Backend: AssociationBackend + 'static,
{
    if chunk_specs.is_empty() || settings.gpu_genotype_format == g_plan::GpuGenotypeFormat::Dosage {
        return Ok(PlannedGenotypeDelivery::Host);
    }
    if settings.gpu_genotype_format == g_plan::GpuGenotypeFormat::Packed8
        && backend.supports_prepared_hardcalls()
        && let Some(matrix) = read_session.prepared_hardcalls()?
    {
        return Ok(PlannedGenotypeDelivery::Hardcalls(matrix));
    }
    let compatible_chunks;
    let compressed_chunks = if settings.gpu_genotype_format == g_plan::GpuGenotypeFormat::Mixed {
        compatible_chunks = chunk_specs
            .iter()
            .filter(|chunk| {
                genotype_input.reader.supports_compressed_packed8(chunk.variant_start_index..chunk.variant_stop_index)
            })
            .map(|chunk| g_genotype::ChunkSpec {
                variant_start_index: chunk.variant_start_index,
                variant_stop_index: chunk.variant_stop_index,
            })
            .collect::<Vec<_>>();
        if compatible_chunks.is_empty() {
            return Ok(PlannedGenotypeDelivery::Host);
        }
        if backend.genotype_delivery_capability() != GenotypeDeliveryCapability::RawDeflatePacked8 {
            return Err(DeliveryError::InvalidInput(
                "Mixed genotype delivery requires a backend with raw-DEFLATE packed8 support.".to_string(),
            ));
        }
        compatible_chunks.as_slice()
    } else if backend.genotype_delivery_capability() == GenotypeDeliveryCapability::RawDeflatePacked8 {
        chunk_specs
    } else {
        return Ok(PlannedGenotypeDelivery::Host);
    };
    Ok(match genotype_input.compressed_layout_for_chunks(compressed_chunks)? {
        Some(layout) => PlannedGenotypeDelivery::CompressedPacked8(layout),
        None => PlannedGenotypeDelivery::Host,
    })
}

pub(crate) fn plan_association_delivery<BackendError, InterruptionError>(
    genotype_input: &PreparedGenotypeInput,
    request: &mut AssociationDeliveryRequest,
) -> DeliveryResult<Vec<g_genotype::ChunkSpec>, BackendError, InterruptionError> {
    let committed_chunk_identifiers =
        intersect_committed_chunk_identifier_sets(&request.settings.committed_chunk_identifier_sets);
    let chunk_specs = genotype_input
        .reader
        .plan_chromosome_homogeneous_chunks(genotype_input.chunk_size, &committed_chunk_identifiers)?;
    let chromosome_blocks = planned_chromosome_blocks(genotype_input, &chunk_specs)?;
    request.group.plan_prediction_uses(&chromosome_blocks)?;
    if let Some(progress) = request.settings.progress.as_ref() {
        progress.initialize(&chunk_specs)?;
    }
    Ok(chunk_specs)
}

pub(crate) fn group_preparation_input(
    group: &mut g_input::AlignedPhenotypeGroup,
    genotype_transfer: GenotypeTransferPreparation,
) -> GroupPreparationInput {
    let sample_count = group.sample_indices.len();
    GroupPreparationInput {
        phenotypes: TraitMajorMatrix {
            values: std::mem::take(&mut group.phenotype_values),
            trait_count: group.phenotype_group.phenotype_names.len(),
            sample_count,
        },
        covariates: SampleMajorCovariateMatrix {
            values: std::mem::take(&mut group.covariate_values),
            sample_count,
            covariate_count: group.covariate_names.len(),
        },
        genotype_transfer,
    }
}

fn planned_chromosome_blocks(
    genotype_input: &PreparedGenotypeInput,
    chunk_specs: &[g_genotype::ChunkSpec],
) -> Result<Vec<Arc<str>>, BgenError> {
    let mut chromosome_blocks = Vec::new();
    for chunk_spec in chunk_specs {
        if chunk_spec.variant_start_index >= chunk_spec.variant_stop_index {
            return Err(BgenError::Range("Planned association chunk is empty.".to_string()));
        }
        let metadata = genotype_input
            .reader
            .variant_metadata_slice(chunk_spec.variant_start_index, chunk_spec.variant_start_index + 1)?;
        let chromosome = metadata
            .shared_chromosome(0)
            .ok_or_else(|| BgenError::Range("Planned association chunk has no chromosome label.".to_string()))?;
        if chromosome_blocks.last().is_none_or(|previous: &Arc<str>| previous.as_ref() != chromosome.as_ref()) {
            chromosome_blocks.push(chromosome);
        }
    }
    Ok(chromosome_blocks)
}

pub(crate) fn prepare_chromosome_state<Backend, InterruptionError>(
    backend: &Backend,
    group_state: &Backend::GroupState,
    group: &mut g_input::AlignedPhenotypeGroup,
    settings: &AssociationDeliverySettings,
    chromosome: &str,
    warnings: &mut Vec<DeliveryWarning>,
) -> DeliveryResult<Backend::ChromosomeState, Backend::Error, InterruptionError>
where
    Backend: AssociationBackend + 'static,
{
    let predictions = group.take_chromosome_prediction_matrix(chromosome)?;
    let prepared_chromosome = backend
        .prepare_chromosome(group_state, predictions)
        .map_err(|source| DeliveryError::Backend { stage: "prepare_chromosome", source })?;
    if let Some(logistic_converged) = prepared_chromosome.null_logistic_converged.as_ref()
        && let Err(error) = enforce_null_logistic_policy::<Backend::Error, InterruptionError>(
            chromosome,
            logistic_converged,
            &group.phenotype_group.phenotype_names,
            settings.null_logistic_nonconvergence_policy,
            warnings,
        )
    {
        backend.release_chromosome(prepared_chromosome.state);
        return Err(error);
    }
    Ok(prepared_chromosome.state)
}

fn enforce_null_logistic_policy<BackendError, InterruptionError>(
    chromosome: &str,
    convergence_flags: &[bool],
    phenotype_names: &[String],
    policy: g_plan::NullLogisticNonconvergencePolicy,
    warnings: &mut Vec<DeliveryWarning>,
) -> DeliveryResult<(), BackendError, InterruptionError> {
    match plan_null_logistic_nonconvergence(chromosome, convergence_flags, phenotype_names, policy)? {
        NullLogisticNonconvergenceAction::Continue => Ok(()),
        NullLogisticNonconvergenceAction::Fail(message) => Err(DeliveryError::NullLogisticNonconvergence(message)),
        NullLogisticNonconvergenceAction::Warn { message, nonconverged_count } => {
            warnings.push(DeliveryWarning {
                chromosome: chromosome.to_string(),
                message,
                nonconverged_count,
                total_fit_count: convergence_flags.len(),
            });
            Ok(())
        }
    }
}

pub(crate) fn validate_delivery_request<BackendError, InterruptionError>(
    request: &AssociationDeliveryRequest,
) -> DeliveryResult<(), BackendError, InterruptionError> {
    let trait_count = request.group.phenotype_group.phenotype_names.len();
    if trait_count == 0 {
        return Err(DeliveryError::InvalidInput("phenotype group contains no traits".to_string()));
    }
    if request.group.sample_indices.is_empty() {
        return Err(DeliveryError::InvalidInput("phenotype group contains no aligned samples".to_string()));
    }
    if request.settings.writer_sessions.len() != trait_count {
        return Err(DeliveryError::InvalidInput(format!(
            "output writer count {} does not match trait count {trait_count}",
            request.settings.writer_sessions.len()
        )));
    }
    if request.settings.committed_chunk_identifier_sets.len() != trait_count {
        return Err(DeliveryError::InvalidInput(format!(
            "committed chunk set count {} does not match trait count {trait_count}",
            request.settings.committed_chunk_identifier_sets.len()
        )));
    }
    Ok(())
}

fn drain_available_batches<Backend, InterruptionError>(
    pipeline: &mut AssociationBatchPipeline<'_, Backend>,
    settings: &AssociationDeliverySettings,
) -> DeliveryResult<(), Backend::Error, InterruptionError>
where
    Backend: AssociationBackend + 'static,
{
    while let Some(completed_batch) = pipeline.try_receive()? {
        write_completed_batch(completed_batch, settings)?;
    }
    Ok(())
}

pub(crate) fn submit_batch<Backend, InterruptionError>(
    pipeline: &mut AssociationBatchPipeline<'_, Backend>,
    scheduled_batch: ScheduledAssociationBatch,
    settings: &AssociationDeliverySettings,
) -> DeliveryResult<(), Backend::Error, InterruptionError>
where
    Backend: AssociationBackend + 'static,
{
    let mut pending_batch = scheduled_batch;
    loop {
        match pipeline.try_submit(pending_batch)? {
            None => return Ok(()),
            Some(returned_batch) => {
                if let Some(completed_batch) = pipeline.wait_for_capacity_or_result()? {
                    write_completed_batch(completed_batch, settings)?;
                }
                pending_batch = returned_batch;
            }
        }
    }
}

pub(crate) fn drain_pending_batches<Backend, InterruptionError>(
    pipeline: &mut AssociationBatchPipeline<'_, Backend>,
    settings: &AssociationDeliverySettings,
) -> DeliveryResult<(), Backend::Error, InterruptionError>
where
    Backend: AssociationBackend + 'static,
{
    while !pipeline.is_drained() {
        write_completed_batch(pipeline.receive()?, settings)?;
    }
    Ok(())
}

pub(crate) fn finish_and_drain_pipeline<Backend, InterruptionError>(
    pipeline: &mut AssociationBatchPipeline<'_, Backend>,
    settings: &AssociationDeliverySettings,
) -> DeliveryResult<(), Backend::Error, InterruptionError>
where
    Backend: AssociationBackend + 'static,
{
    drain_pending_batches(pipeline, settings)?;
    pipeline.release_chromosome()?;
    pipeline.close_submission();
    pipeline.join()?;
    Ok(())
}

fn write_completed_batch<BackendError, InterruptionError>(
    completed_batch: CompletedAssociationBatch,
    settings: &AssociationDeliverySettings,
) -> DeliveryResult<(), BackendError, InterruptionError> {
    let CompletedAssociationBatch { context, statistics, result } = completed_batch;
    let AssociationBatchContext { variant_start_index, metadata, active_trait_selection, posterior_info } = context;
    let active_trait_indices = match &active_trait_selection {
        ActiveTraitSelection::All => None,
        ActiveTraitSelection::Indices(indices) => Some(indices.as_slice()),
    };
    let variant_count = metadata.row_count();
    let info = match (&settings.info_filter, posterior_info) {
        (Some(filter), Some(measurements)) => Some(filter.select(measurements)),
        (None, None) => None,
        _ => return Err(DeliveryError::InvalidInput("Posterior INFO and output policy disagree.".to_string())),
    };
    write_host_association_batch(
        info,
        &settings.writer_sessions,
        active_trait_indices,
        variant_start_index,
        metadata,
        statistics,
        result,
    )?;
    if let Some(progress) = settings.progress.as_ref() {
        progress.record_writer_accepted(variant_count)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Eq, PartialEq, thiserror::Error)]
    #[error("test backend failure")]
    struct TestBackendError;

    #[derive(Debug, Eq, PartialEq, thiserror::Error)]
    #[error("test interruption")]
    struct TestInterruption;

    #[test]
    fn delivery_policy_continues_when_every_null_model_converges() {
        let mut warnings = Vec::new();
        enforce_null_logistic_policy::<TestBackendError, TestInterruption>(
            "22",
            &[true, true],
            &["trait-a".to_string(), "trait-b".to_string()],
            g_plan::NullLogisticNonconvergencePolicy::Fail,
            &mut warnings,
        )
        .expect("converged models continue");
        assert_eq!(warnings, Vec::<DeliveryWarning>::new());
    }

    #[test]
    fn delivery_policy_records_structured_warning_counts() {
        let mut warnings = Vec::new();
        enforce_null_logistic_policy::<TestBackendError, TestInterruption>(
            "7",
            &[false, true, false],
            &["trait-a".to_string(), "trait-b".to_string(), "trait-c".to_string()],
            g_plan::NullLogisticNonconvergencePolicy::Warn,
            &mut warnings,
        )
        .expect("warning policy continues");
        assert_eq!(
            warnings,
            vec![DeliveryWarning {
                chromosome: "7".to_string(),
                message: "Binary null logistic model did not converge for chromosome 7: trait-a, trait-c. Continuing because --null_logistic_nonconvergence_policy=warn.".to_string(),
                nonconverged_count: 2,
                total_fit_count: 3,
            }]
        );
    }

    #[test]
    fn delivery_policy_stops_without_recording_a_warning_under_fail_policy() {
        let mut warnings = Vec::new();
        let error = enforce_null_logistic_policy::<TestBackendError, TestInterruption>(
            "1",
            &[true, false],
            &["trait-a".to_string(), "trait-b".to_string()],
            g_plan::NullLogisticNonconvergencePolicy::Fail,
            &mut warnings,
        )
        .expect_err("fail policy stops the delivery");
        assert!(matches!(
            error,
            DeliveryError::NullLogisticNonconvergence(message)
                if message.contains("chromosome 1: trait-b")
        ));
        assert_eq!(warnings, Vec::<DeliveryWarning>::new());
    }
}
