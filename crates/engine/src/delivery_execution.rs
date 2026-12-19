//! Association delivery execution independent of Python.

use std::sync::Arc;

use g_genotype::{BgenError, GenotypeBatch, GenotypeBatchPayload, GenotypeError};
use g_input::PredictionError;
use g_output::{NativeVariantMetadataHandle, OutputError};

use crate::association_scheduler::{
    AssociationBatchPipeline, CompletedAssociationBatch, ScheduledAssociationBatch, SchedulerError,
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

#[derive(Debug, Default, Eq, PartialEq)]
pub(crate) struct AssociationDeliveryReport {
    pub(crate) processed_chunk_count: usize,
    pub(crate) host_decode_count: usize,
    pub(crate) nvcomp_decode_count: usize,
    pub(crate) shared_source_decode_count: usize,
    pub(crate) firth_candidate_count: usize,
    pub(crate) warnings: Vec<DeliveryWarning>,
}

enum PlannedGenotypeDelivery {
    Host,
    CompressedPacked8(Arc<g_genotype::CompressedPacked8BatchLayout>),
}

impl AssociationDeliveryReport {
    fn finish_direct_delivery(&mut self, delivery: &PlannedGenotypeDelivery, firth_candidate_count: usize) {
        self.firth_candidate_count = firth_candidate_count;
        match delivery {
            PlannedGenotypeDelivery::Host => self.host_decode_count = self.processed_chunk_count,
            PlannedGenotypeDelivery::CompressedPacked8(_) => self.nvcomp_decode_count = self.processed_chunk_count,
        }
    }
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
    #[error("{0}")]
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
        return Ok(AssociationDeliveryReport::default());
    }
    let backend = backend.ok_or_else(|| {
        DeliveryError::InvalidInput("Pending association chunks require an initialized backend.".to_string())
    })?;
    let read_session = genotype_input.reader.read_session(&request.group.sample_indices)?;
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
    let genotype_delivery = plan_genotype_delivery(genotype_input, backend.as_ref(), &request.settings, &chunk_specs)?;
    let genotype_transfer = match &genotype_delivery {
        PlannedGenotypeDelivery::Host => GenotypeTransferPreparation::Host,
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
        let mut report = AssociationDeliveryReport::default();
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
                let chromosome_state = prepare_chromosome_state(
                    backend.as_ref(),
                    &group_state,
                    &mut request.group,
                    &request.settings,
                    &chromosome,
                    &mut report.warnings,
                )?;
                pipeline.prepare_chromosome(chromosome_state)?;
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
            let sample_count = request.group.sample_indices.len();
            let genotypes = match &genotype_delivery {
                PlannedGenotypeDelivery::Host => read_session.decode_variant_major_batch_with_format(
                    chunk_spec.variant_start_index,
                    chunk_spec.variant_stop_index,
                    compute_variant_count,
                    if request.settings.gpu_genotype_format == g_plan::GpuGenotypeFormat::Packed8 {
                        g_genotype::VariantMajorFormat::Packed8
                    } else if request.settings.orient_firth_dosages {
                        g_genotype::VariantMajorFormat::OrientedDosage
                    } else {
                        g_genotype::VariantMajorFormat::Dosage
                    },
                    request.settings.statistics_policy,
                )?,
                PlannedGenotypeDelivery::CompressedPacked8(layout) => {
                    let logical_variant_count = chunk_spec.variant_stop_index - chunk_spec.variant_start_index;
                    GenotypeBatch {
                        variant_start_index: chunk_spec.variant_start_index,
                        logical_variant_count,
                        compute_variant_count,
                        sample_count,
                        payload: GenotypeBatchPayload::CompressedPacked8(read_session.pack_compressed_packed8_batch(
                            layout,
                            chunk_spec.variant_start_index,
                            chunk_spec.variant_stop_index,
                        )?),
                    }
                }
            };
            debug_assert_eq!(genotypes.sample_count, sample_count);
            let scheduled_batch = ScheduledAssociationBatch {
                genotypes,
                metadata: NativeVariantMetadataHandle::try_new(&metadata)?,
                active_trait_selection,
            };
            submit_batch(&mut pipeline, scheduled_batch, &request.settings)?;
            report.processed_chunk_count += 1;
            drain_available_batches(&mut pipeline, &request.settings)?;
        }

        finish_and_drain_pipeline(&mut pipeline, &request.settings)?;
        check_interruption().map_err(DeliveryError::Interrupted)?;
        report.finish_direct_delivery(&genotype_delivery, pipeline.firth_candidate_count());
        Ok(report)
    })();
    backend.release_group(group_state);
    delivery_result
}

fn plan_genotype_delivery<Backend, InterruptionError>(
    genotype_input: &PreparedGenotypeInput,
    backend: &Backend,
    settings: &AssociationDeliverySettings,
    chunk_specs: &[g_genotype::ChunkSpec],
) -> DeliveryResult<PlannedGenotypeDelivery, Backend::Error, InterruptionError>
where
    Backend: AssociationBackend + 'static,
{
    if chunk_specs.is_empty()
        || settings.gpu_genotype_format != g_plan::GpuGenotypeFormat::Packed8
        || backend.genotype_delivery_capability() != GenotypeDeliveryCapability::RawDeflatePacked8
    {
        return Ok(PlannedGenotypeDelivery::Host);
    }
    Ok(match genotype_input.compressed_layout_for_chunks(chunk_specs)? {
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
    let result = enforce_null_model_policy::<Backend::Error, InterruptionError>(
        chromosome,
        prepared_chromosome.null_logistic_converged.as_deref(),
        prepared_chromosome.null_firth_converged.as_deref(),
        &group.phenotype_group.phenotype_names,
        settings.null_logistic_nonconvergence_policy,
        warnings,
        |trait_index, model| settings.writer_sessions[trait_index].record_null_model_failure(model, chromosome),
    );
    if let Err(error) = result {
        backend.release_chromosome(prepared_chromosome.state);
        return Err(error);
    }
    Ok(prepared_chromosome.state)
}

fn enforce_null_model_policy<BackendError, InterruptionError>(
    chromosome: &str,
    logistic_converged: Option<&[bool]>,
    firth_converged: Option<&[bool]>,
    phenotype_names: &[String],
    policy: g_plan::NullLogisticNonconvergencePolicy,
    warnings: &mut Vec<DeliveryWarning>,
    mut record_failure: impl FnMut(usize, g_plan::BinaryNullModel) -> Result<(), OutputError>,
) -> DeliveryResult<(), BackendError, InterruptionError> {
    let mut errors = Vec::new();
    for (model, flags) in
        [(g_plan::BinaryNullModel::Logistic, logistic_converged), (g_plan::BinaryNullModel::Firth, firth_converged)]
    {
        let Some(convergence_flags) = flags else { continue };
        let plan = plan_null_logistic_nonconvergence(
            model,
            chromosome,
            convergence_flags,
            false,
            Some(phenotype_names),
            policy.as_str(),
        )?;
        for &trait_index in &plan.failed_trait_indices {
            record_failure(trait_index, model)?;
        }
        match plan.action {
            NullLogisticNonconvergenceAction::Continue => {}
            NullLogisticNonconvergenceAction::Fail => {
                errors.push(plan.message.unwrap_or_else(|| "Binary null model did not converge.".to_string()));
            }
            NullLogisticNonconvergenceAction::Warn => {
                warnings.push(DeliveryWarning {
                    chromosome: chromosome.to_string(),
                    message: plan.warning_message.unwrap_or_else(|| {
                        "Binary null model did not converge. Continuing under warning policy.".to_string()
                    }),
                    nonconverged_count: plan.nonconverged_count,
                    total_fit_count: plan.total_fit_count,
                });
            }
        }
    }
    if errors.is_empty() { Ok(()) } else { Err(DeliveryError::NullLogisticNonconvergence(errors.join(" "))) }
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
                write_completed_batch(pipeline.receive()?, settings)?;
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
    let CompletedAssociationBatch { context, statistics, result, .. } = completed_batch;
    let crate::association_scheduler::AssociationBatchContext { variant_start_index, metadata, active_trait_selection } =
        context;
    let active_trait_indices = match &active_trait_selection {
        ActiveTraitSelection::All => None,
        ActiveTraitSelection::Indices(indices) => Some(indices.as_slice()),
    };
    let variant_count = metadata.row_count();
    write_host_association_batch(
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
        enforce_null_model_policy::<TestBackendError, TestInterruption>(
            "22",
            Some(&[true, true]),
            None,
            &["trait-a".to_string(), "trait-b".to_string()],
            g_plan::NullLogisticNonconvergencePolicy::Fail,
            &mut warnings,
            |_, _| Ok(()),
        )
        .expect("converged models continue");
        assert!(warnings.is_empty());
    }

    #[test]
    fn delivery_policy_records_structured_warning_counts() {
        let mut warnings = Vec::new();
        enforce_null_model_policy::<TestBackendError, TestInterruption>(
            "7",
            Some(&[false, true, false]),
            None,
            &["trait-a".to_string(), "trait-b".to_string(), "trait-c".to_string()],
            g_plan::NullLogisticNonconvergencePolicy::Warn,
            &mut warnings,
            |_, _| Ok(()),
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
    fn delivery_policy_records_both_failed_models_before_stopping() {
        let mut warnings = Vec::new();
        let mut failures = Vec::new();
        let error = enforce_null_model_policy::<TestBackendError, TestInterruption>(
            "1",
            Some(&[false, true]),
            Some(&[true, false]),
            &["trait-a".to_string(), "trait-b".to_string()],
            g_plan::NullLogisticNonconvergencePolicy::Fail,
            &mut warnings,
            |trait_index, model| {
                failures.push((trait_index, model));
                Ok(())
            },
        )
        .expect_err("both models failed");
        assert_eq!(failures, vec![(0, g_plan::BinaryNullModel::Logistic), (1, g_plan::BinaryNullModel::Firth)]);
        assert!(error.to_string().contains("logistic model did not converge for chromosome 1: trait-a"));
        assert!(error.to_string().contains("Firth model did not converge for chromosome 1: trait-b"));
        assert!(warnings.is_empty());
    }

    #[test]
    fn delivery_policy_stops_without_recording_a_warning_under_fail_policy() {
        let mut warnings = Vec::new();
        let error = enforce_null_model_policy::<TestBackendError, TestInterruption>(
            "1",
            Some(&[true, false]),
            None,
            &["trait-a".to_string(), "trait-b".to_string()],
            g_plan::NullLogisticNonconvergencePolicy::Fail,
            &mut warnings,
            |_, _| Ok(()),
        )
        .expect_err("fail policy stops the delivery");
        assert!(matches!(
            error,
            DeliveryError::NullLogisticNonconvergence(message)
                if message.contains("chromosome 1: trait-b")
        ));
        assert!(warnings.is_empty());
    }
}
