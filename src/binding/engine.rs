//! Private PyO3 adapter for the coarse JAX association backend.

mod array_conversion;
mod ffi_registration;
#[cfg(target_os = "linux")]
mod slab;

use std::sync::{Arc, OnceLock};

use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyUntypedArray};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

use g_engine as native_engine;
use g_genotype as native_genotype;
use g_input as native_input;

/// Private adapter implementing the Python-free engine contract.
pub(crate) struct PyJaxBackend {
    backend: Py<PyAny>,
    genotype_delivery_capability: native_engine::GenotypeDeliveryCapability,
    kind: BackendKind,
    resident_packed8: bool,
    #[cfg(target_os = "linux")]
    upload_pool: Option<g_genotype_cuda::UploadPool>,
}

impl PyJaxBackend {
    #[cfg(target_os = "linux")]
    fn try_upload(
        &self,
        pool: &g_genotype_cuda::UploadPool,
        group: &Py<PyAny>,
        input: &native_genotype::GenotypeBatch,
        batch: &native_genotype::CompressedPacked8Batch,
    ) -> Result<Option<g_genotype_cuda::PendingUpload>, PyJaxBackendError> {
        let slab = batch.raw_deflate_slab();
        if !self.resident_packed8 {
            return Ok(pool.start(slab)?);
        }
        let Some(generation) = batch.verified_index_generation() else {
            return Ok(None);
        };
        let cache = Python::attach(|py| -> PyResult<_> {
            let selection = group.bind(py).getattr("compressed_transfer_selection")?;
            PyModule::import(py, "g.backend.packed8_cache")?
                .call_method1(
                    "uncacheable_upload",
                    (
                        selection,
                        generation,
                        input.variant_start_index,
                        input.logical_variant_count,
                        input.compute_variant_count,
                        slab.len(),
                    ),
                )
                .map(|value| (!value.is_none()).then(|| value.unbind()))
        })
        .map_err(PyJaxBackendError::Python)?;
        let Some(cache) = cache else {
            return Ok(None);
        };
        // Unavailable slots fall back to the regular path, which counts its own miss.
        let pending = pool.start(slab);
        if !matches!(pending, Ok(None)) {
            Python::attach(|py| cache.bind(py).call_method0("record_miss").map(|_| ()))
                .map_err(PyJaxBackendError::Python)?;
        }
        Ok(pending?)
    }

    pub(super) fn packed8_validation(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.resident_packed8.then(|| self.backend.getattr(py, "packed8_validation")).transpose()
    }
}

#[derive(Clone, Copy)]
enum BackendKind {
    Linear,
    BinaryScore,
    BinaryFirth,
}

/// A verified cache entry owns the columns only for the lifetime of its decoded block.
#[pyclass(frozen)]
struct OutputColumnOwner {
    columns: Arc<OnceLock<g_output::NativeChunkHandle>>,
}

pub(crate) enum JaxInput {
    Device(JaxBatch),
    #[cfg(target_os = "linux")]
    Upload(Box<slab::Upload>),
}

enum BatchStatistics {
    Decoded(g_genotype_contracts::ChunkOutputStatistics),
    Packed8(Option<Arc<OnceLock<g_output::NativeChunkHandle>>>),
    Cached(g_output::NativeChunkHandle),
}

pub(crate) struct JaxBatch {
    payload: Py<PyAny>,
    statistics: BatchStatistics,
}

/// Error crossing the engine-to-Python backend boundary.
#[derive(Debug)]
pub(crate) enum PyJaxBackendError {
    InvalidInput(String),
    Python(PyErr),
}

impl std::fmt::Display for PyJaxBackendError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(formatter, "invalid JAX backend input: {message}"),
            Self::Python(error) => write!(formatter, "Python JAX backend failed: {error}"),
        }
    }
}

impl std::error::Error for PyJaxBackendError {}

pub(crate) fn create_jax_backend(
    py: Python<'_>,
    device: g_plan::Device,
    plan: g_runner::JaxAssociationBackendPlan<'_>,
) -> PyResult<PyJaxBackend> {
    ffi_registration::validate_jax_runtime_versions(py)?;
    let genotype_delivery_capability = match device {
        g_plan::Device::Cpu => native_engine::GenotypeDeliveryCapability::HostOnly,
        g_plan::Device::Gpu => native_engine::GenotypeDeliveryCapability::RawDeflatePacked8,
    };
    let backend_module = PyModule::import(py, "g.jax_backend")?;
    // The producer stays in the initiating execution context for the whole run.
    let resident_packed8 = device == g_plan::Device::Gpu
        && PyModule::import(py, "g.backend.packed8_cache")?.call_method0("cache_active")?.is_truthy()?;
    #[cfg(target_os = "linux")]
    let upload_pool =
        if matches!(plan, g_runner::JaxAssociationBackendPlan::BinaryFirth { .. }) && device == g_plan::Device::Gpu {
            slab::single_device_pool(py)?
        } else {
            None
        };
    let create = |backend, kind| PyJaxBackend {
        backend,
        genotype_delivery_capability,
        kind,
        resident_packed8,
        #[cfg(target_os = "linux")]
        upload_pool,
    };
    match plan {
        g_runner::JaxAssociationBackendPlan::Linear(kernel) => {
            let keyword_arguments = PyDict::new(py);
            keyword_arguments.set_item("minimum_variance", kernel.minimum_variance.get())?;
            keyword_arguments.set_item("relative_variance_tolerance", kernel.relative_variance_tolerance.get())?;
            let backend = backend_module.getattr("LinearJaxBackend")?.call((), Some(&keyword_arguments))?.unbind();
            Ok(create(backend, BackendKind::Linear))
        }
        g_runner::JaxAssociationBackendPlan::BinaryScore(kernels) => {
            let keyword_arguments = binary_score_backend_keyword_arguments(py, kernels)?;
            let backend = backend_module.getattr("BinaryScoreJaxBackend")?.call((), Some(&keyword_arguments))?.unbind();
            Ok(create(backend, BackendKind::BinaryScore))
        }
        g_runner::JaxAssociationBackendPlan::BinaryFirth { correction, kernels } => {
            let use_cuda_firth_components =
                device == g_plan::Device::Gpu && ffi_registration::register_firth_components_ffi_target(py)?;
            let keyword_arguments =
                binary_firth_backend_keyword_arguments(py, kernels, *correction, use_cuda_firth_components)?;
            let backend = backend_module.getattr("BinaryFirthJaxBackend")?.call((), Some(&keyword_arguments))?.unbind();
            Ok(create(backend, BackendKind::BinaryFirth))
        }
    }
}

fn binary_score_backend_keyword_arguments<'py>(
    py: Python<'py>,
    kernels: &g_plan::KernelPlan,
) -> PyResult<Bound<'py, PyDict>> {
    let keyword_arguments = PyDict::new(py);
    keyword_arguments.set_item("minimum_probability", kernels.binary_null.minimum_probability.get())?;
    keyword_arguments.set_item("minimum_variance", kernels.binary_null.minimum_variance.get())?;
    keyword_arguments.set_item("relative_variance_tolerance", kernels.binary_null.relative_variance_tolerance.get())?;
    keyword_arguments.set_item("null_logistic_maximum_iterations", kernels.binary_null.maximum_iterations)?;
    keyword_arguments
        .set_item("null_logistic_coefficient_tolerance", kernels.binary_null.coefficient_tolerance.get())?;
    Ok(keyword_arguments)
}

fn binary_firth_backend_keyword_arguments<'py>(
    py: Python<'py>,
    kernels: &g_plan::KernelPlan,
    correction: g_plan::CorrectionPlan,
    use_cuda_firth_components: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let keyword_arguments = binary_score_backend_keyword_arguments(py, kernels)?;
    keyword_arguments.set_item("p_threshold", correction.p_threshold.get())?;
    keyword_arguments.set_item("firth_se", correction.firth_se)?;
    keyword_arguments.set_item("firth_batch_size", kernels.firth.batch_size)?;
    keyword_arguments.set_item("firth_candidate_capacity", kernels.firth.candidate_capacity)?;
    keyword_arguments.set_item("firth_maximum_iterations", kernels.firth.maximum_iterations)?;
    keyword_arguments.set_item("firth_gradient_tolerance", kernels.firth.gradient_tolerance.get())?;
    keyword_arguments.set_item("firth_maximum_step_size", kernels.firth.maximum_step_size.get())?;
    keyword_arguments.set_item("firth_pseudo_maximum_iterations", kernels.firth.pseudo_maximum_iterations)?;
    keyword_arguments
        .set_item("firth_pseudo_inner_maximum_iterations", kernels.firth.pseudo_inner_maximum_iterations)?;
    keyword_arguments.set_item("firth_line_search_maximum_attempts", kernels.firth.line_search_maximum_attempts)?;
    keyword_arguments
        .set_item("firth_sparse_carrier_dosage_threshold", kernels.firth.sparse_carrier_dosage_threshold.get())?;
    keyword_arguments.set_item("use_cuda_firth_components", use_cuda_firth_components)?;
    keyword_arguments.set_item("null_firth_maximum_iterations", kernels.null_firth.maximum_iterations)?;
    keyword_arguments.set_item("null_firth_gradient_tolerance", kernels.null_firth.gradient_tolerance.get())?;
    keyword_arguments.set_item("null_firth_maximum_step_size", kernels.null_firth.maximum_step_size.get())?;
    keyword_arguments
        .set_item("null_firth_fallback_iteration_multiplier", kernels.null_firth.fallback_iteration_multiplier)?;
    keyword_arguments.set_item("null_firth_fallback_step_divisor", kernels.null_firth.fallback_step_divisor.get())?;
    keyword_arguments
        .set_item("null_firth_line_search_maximum_attempts", kernels.null_firth.line_search_maximum_attempts)?;
    keyword_arguments.set_item("null_firth_step_halving_scale", kernels.null_firth.step_halving_scale.get())?;
    Ok(keyword_arguments)
}

impl native_engine::AssociationBackend for PyJaxBackend {
    type ChromosomeState = Py<PyAny>;
    type TransferredInput = JaxInput;
    type SharedSourceBatch = Py<PyAny>;
    type DeviceResult = JaxBatch;
    type Error = PyJaxBackendError;
    type GroupState = Arc<Py<PyAny>>;

    fn genotype_delivery_capability(&self) -> native_engine::GenotypeDeliveryCapability {
        self.genotype_delivery_capability
    }

    fn supports_binary_dosage_storage(&self) -> bool {
        self.genotype_delivery_capability == native_engine::GenotypeDeliveryCapability::HostOnly
            && matches!(self.kind, BackendKind::BinaryScore)
    }

    fn supports_prepared_hardcalls(&self) -> bool {
        !self.resident_packed8
            && self.genotype_delivery_capability == native_engine::GenotypeDeliveryCapability::RawDeflatePacked8
    }

    fn supports_shared_source_batches(&self) -> bool {
        self.genotype_delivery_capability == native_engine::GenotypeDeliveryCapability::RawDeflatePacked8
    }

    fn prepare_shared_source(
        &self,
        input: native_genotype::GenotypeBatch,
    ) -> Result<Option<Self::SharedSourceBatch>, Self::Error> {
        if !self.supports_shared_source_batches() {
            return Ok(None);
        }
        let native_genotype::GenotypeBatchPayload::CompressedPacked8(batch) = input.payload else {
            return Err(PyJaxBackendError::InvalidInput("shared source requires compressed packed8 input".to_string()));
        };
        Python::attach(|py| {
            let arrays = array_conversion::compressed_batch_arrays(py, batch, input.logical_variant_count)?;
            self.backend
                .bind(py)
                .call_method1(
                    "prepare_shared_source",
                    (arrays.slab, arrays.metadata, input.compute_variant_count, input.sample_count),
                )
                .map(Bound::unbind)
                .map(Some)
                .map_err(PyJaxBackendError::Python)
        })
    }

    fn select_shared_source(
        &self,
        group: &Self::GroupState,
        source: &Self::SharedSourceBatch,
    ) -> Result<Option<Self::TransferredInput>, Self::Error> {
        if !self.supports_shared_source_batches() {
            return Ok(None);
        }
        Python::attach(|py| {
            self.backend
                .bind(py)
                .call_method1("select_shared_source", (group.bind(py), source.bind(py)))
                .map(Bound::unbind)
                .map(|payload| JaxInput::Device(JaxBatch { payload, statistics: BatchStatistics::Packed8(None) }))
                .map(Some)
                .map_err(PyJaxBackendError::Python)
        })
    }

    fn release_shared_source(&self, source: Self::SharedSourceBatch) {
        Python::attach(|_| drop(source));
    }

    fn prepare_group(&self, input: native_engine::GroupPreparationInput) -> Result<Self::GroupState, Self::Error> {
        Python::attach(|py| {
            let native_engine::GroupPreparationInput { phenotypes, covariates, genotype_transfer } = input;
            let phenotype_matrix = array_conversion::numeric_input(
                py,
                self.kind,
                (phenotypes.trait_count, phenotypes.sample_count),
                phenotypes.values,
            )?;
            let covariate_matrix = array_conversion::numeric_input(
                py,
                self.kind,
                (covariates.sample_count, covariates.covariate_count),
                covariates.values,
            )?;
            prepare_python_group(py, self.backend.bind(py), &phenotype_matrix, &covariate_matrix, genotype_transfer)
                .map(Bound::unbind)
                .map(Arc::new)
                .map_err(PyJaxBackendError::Python)
        })
    }

    fn release_group(&self, group: Self::GroupState) {
        Python::attach(|_| drop(group));
    }

    fn prepare_chromosome(
        &self,
        group: &Self::GroupState,
        predictions: native_input::ChromosomePredictionMatrix,
    ) -> Result<native_engine::PreparedChromosome<Self::ChromosomeState>, Self::Error> {
        Python::attach(|py| {
            let prediction_matrix = array_conversion::numeric_input(
                py,
                self.kind,
                (predictions.trait_count, predictions.sample_count),
                predictions.prediction_values,
            )?;
            let state = self
                .backend
                .bind(py)
                .call_method1("prepare_chromosome", (group.bind(py), prediction_matrix))
                .map_err(PyJaxBackendError::Python)?;
            let null_logistic_convergence = match self.kind {
                BackendKind::Linear => None,
                BackendKind::BinaryScore => Some(state.getattr("null_logistic_converged")),
                BackendKind::BinaryFirth => Some(
                    state.getattr("score_state").and_then(|score_state| score_state.getattr("null_logistic_converged")),
                ),
            }
            .transpose()
            .map_err(PyJaxBackendError::Python)?;
            let null_logistic_converged = if let Some(convergence_values) = null_logistic_convergence {
                let host_values = convergence_values.call_method0("__array__").map_err(PyJaxBackendError::Python)?;
                let readonly_values = host_values
                    .cast::<PyArray1<bool>>()
                    .map_err(|error| PyJaxBackendError::InvalidInput(error.to_string()))?
                    .readonly();
                Some(
                    readonly_values
                        .as_slice()
                        .map_err(|error| PyJaxBackendError::InvalidInput(error.to_string()))?
                        .to_vec(),
                )
            } else {
                None
            };
            Ok(native_engine::PreparedChromosome { state: state.unbind(), null_logistic_converged })
        })
    }

    fn release_chromosome(&self, chromosome: Self::ChromosomeState) {
        Python::attach(|_| drop(chromosome));
    }

    fn reuse_compressed_batch(
        &self,
        group: &Self::GroupState,
        index_generation: u64,
        variants: std::ops::Range<usize>,
        compute_variant_count: usize,
        slab_byte_count: usize,
    ) -> Result<Option<Self::TransferredInput>, Self::Error> {
        if !self.resident_packed8 {
            return Ok(None);
        }
        Python::attach(|py| {
            let input = self
                .backend
                .bind(py)
                .call_method1(
                    "reuse_compressed_batch",
                    (
                        group.bind(py),
                        index_generation,
                        variants.start,
                        variants.len(),
                        compute_variant_count,
                        slab_byte_count,
                    ),
                )
                .map_err(PyJaxBackendError::Python)?;
            if input.is_none() {
                return Ok(None);
            }
            let owner = input.getattr("output_columns").map_err(PyJaxBackendError::Python)?;
            let statistics = if owner.is_none() {
                BatchStatistics::Packed8(None)
            } else {
                let owner = owner
                    .cast::<OutputColumnOwner>()
                    .map_err(|error| PyJaxBackendError::InvalidInput(error.to_string()))?;
                let columns = owner.get().columns.get().ok_or_else(|| {
                    PyJaxBackendError::InvalidInput("Verified block has no published output columns.".to_string())
                })?;
                BatchStatistics::Cached(columns.clone())
            };
            Ok(Some(JaxInput::Device(JaxBatch { payload: input.unbind(), statistics })))
        })
    }

    fn transfer_batch(
        &self,
        group: &Self::GroupState,
        input: native_genotype::GenotypeBatch,
    ) -> Result<Self::TransferredInput, Self::Error> {
        #[cfg(target_os = "linux")]
        if let Some(pool) = &self.upload_pool
            && let native_genotype::GenotypeBatchPayload::CompressedPacked8(batch) = &input.payload
            && let Some(pending) = self.try_upload(pool, group, &input, batch)?
        {
            // Keep the group and immutable descriptor owner in Rust until the
            // upload worker has confirmed the slab on its own CUDA stream.
            return Ok(JaxInput::Upload(Box::new(slab::Upload { pending, group: Arc::clone(group), input })));
        }
        Python::attach(|py| {
            transfer_genotype_batch(py, self.backend.bind(py), group.bind(py), input, self.resident_packed8, self.kind)
                .map(JaxInput::Device)
        })
    }

    fn prefetch_uploads(&self, input: &Self::TransferredInput) -> bool {
        matches!(self.kind, BackendKind::BinaryFirth)
            && match input {
                JaxInput::Device(batch) => {
                    !self.resident_packed8 && matches!(batch.statistics, BatchStatistics::Packed8(_))
                }
                #[cfg(target_os = "linux")]
                JaxInput::Upload(_) => true,
            }
    }

    fn wait_for_upload(&self, input: Self::TransferredInput) -> Result<Self::TransferredInput, Self::Error> {
        match input {
            #[cfg(target_os = "linux")]
            JaxInput::Upload(upload) => upload.finish(&self.backend).map(JaxInput::Device),
            JaxInput::Device(batch) => {
                Python::attach(|py| batch.payload.bind(py).call_method0("wait_until_ready").map(|_| ()))
                    .map_err(PyJaxBackendError::Python)?;
                Ok(JaxInput::Device(batch))
            }
        }
    }

    fn compute_batch(
        &self,
        chromosome: &Self::ChromosomeState,
        input: Self::TransferredInput,
    ) -> Result<Self::DeviceResult, Self::Error> {
        let input = match input {
            JaxInput::Device(input) => input,
            #[cfg(target_os = "linux")]
            JaxInput::Upload(_) => {
                return Err(PyJaxBackendError::InvalidInput("Cannot compute an unfinished slab upload.".to_string()));
            }
        };
        Python::attach(|py| {
            let payload = self
                .backend
                .bind(py)
                .call_method1("compute_batch", (chromosome.bind(py), input.payload))
                .map_err(PyJaxBackendError::Python)?;
            Ok(JaxBatch { payload: payload.unbind(), statistics: input.statistics })
        })
    }

    fn materialize_batch(
        &self,
        result: Self::DeviceResult,
        active_trait_indices: Option<&[usize]>,
        logical_variant_count: usize,
    ) -> Result<native_engine::MaterializedAssociationBatch, Self::Error> {
        Python::attach(|py| {
            let JaxBatch { payload: result, statistics: output_statistics } = result;
            let active_trait_indices = active_trait_indices.map(|indices| {
                indices
                    .iter()
                    .copied()
                    .map(|index| i32::try_from(index).expect("engine preflight validated JAX int32 trait indices"))
                    .collect::<Vec<_>>()
                    .into_pyarray(py)
            });
            let materialized = self
                .backend
                .bind(py)
                .call_method1("materialize_batch", (result, active_trait_indices, logical_variant_count))
                .map_err(PyJaxBackendError::Python)?;
            array_conversion::parse_host_materialized_batch(
                py,
                &materialized,
                output_statistics,
                logical_variant_count,
                self.kind,
            )
            .map_err(PyJaxBackendError::Python)
        })
    }
}

fn prepare_python_group<'py>(
    py: Python<'py>,
    backend: &Bound<'py, PyAny>,
    phenotype_matrix: &Bound<'py, PyUntypedArray>,
    covariate_matrix: &Bound<'py, PyUntypedArray>,
    genotype_transfer: native_engine::GenotypeTransferPreparation,
) -> PyResult<Bound<'py, PyAny>> {
    match genotype_transfer {
        native_engine::GenotypeTransferPreparation::Host => backend.call_method1(
            "prepare_group",
            (phenotype_matrix, covariate_matrix, py.None(), py.None(), py.None(), py.None()),
        ),
        native_engine::GenotypeTransferPreparation::CompressedPacked8(transfer) => {
            ffi_registration::register_nvcomp_ffi_target(py)?;
            let source_sample_count = transfer.file_sample_count;
            let selected_sample_count = transfer.selected_sample_count;
            match transfer.sample_selection {
                native_genotype::CompressedPacked8SampleSelection::Contiguous { file_index_start } => backend
                    .call_method1(
                        "prepare_group",
                        (
                            phenotype_matrix,
                            covariate_matrix,
                            source_sample_count,
                            selected_sample_count,
                            file_index_start,
                            py.None(),
                        ),
                    ),
                native_genotype::CompressedPacked8SampleSelection::Indexed { file_indices } => {
                    let selected_sample_indices = array_conversion::into_python_sample_selection(py, file_indices)?;
                    backend.call_method1(
                        "prepare_group",
                        (
                            phenotype_matrix,
                            covariate_matrix,
                            source_sample_count,
                            selected_sample_count,
                            py.None(),
                            selected_sample_indices,
                        ),
                    )
                }
            }
        }
    }
}

fn transfer_genotype_batch(
    py: Python<'_>,
    backend: &Bound<'_, PyAny>,
    group: &Bound<'_, PyAny>,
    input: native_genotype::GenotypeBatch,
    resident_packed8: bool,
    kind: BackendKind,
) -> Result<JaxBatch, PyJaxBackendError> {
    let native_genotype::GenotypeBatch {
        variant_start_index,
        logical_variant_count,
        compute_variant_count,
        sample_count,
        payload,
    } = input;
    match payload {
        native_genotype::GenotypeBatchPayload::Decoded { genotypes, statistics } => {
            let output_statistics = statistics.output;
            let native_genotype::ChunkComputeStatistics {
                genotype_mean,
                imputed_dosage_square_sum,
                sparse_candidate_mask,
            } = statistics.compute;
            let genotype_values =
                array_conversion::into_python_genotype_batch(py, genotypes, compute_variant_count, sample_count, kind)?;
            let genotype_mean = array_conversion::numeric_input(py, kind, compute_variant_count, genotype_mean)?;
            let imputed_dosage_square_sum = imputed_dosage_square_sum
                .map(|values| array_conversion::numeric_input(py, kind, compute_variant_count, values))
                .transpose()?;
            backend
                .call_method1(
                    "transfer_batch",
                    (
                        genotype_values,
                        genotype_mean,
                        imputed_dosage_square_sum,
                        sparse_candidate_mask.map(|values| values.into_pyarray(py)),
                    ),
                )
                .map(Bound::unbind)
                .map(|payload| JaxBatch { payload, statistics: BatchStatistics::Decoded(output_statistics) })
                .map_err(PyJaxBackendError::Python)
        }
        native_genotype::GenotypeBatchPayload::Hardcalls(matrix) => {
            let words =
                array_conversion::hardcall_view(py, matrix, variant_start_index, logical_variant_count, sample_count)?;
            let payload = backend
                .call_method1("transfer_hardcalls", (words, sample_count, compute_variant_count))
                .map_err(PyJaxBackendError::Python)?;
            Ok(JaxBatch { payload: payload.unbind(), statistics: BatchStatistics::Packed8(None) })
        }
        native_genotype::GenotypeBatchPayload::CompressedPacked8(batch) => {
            let generation = batch.verified_index_generation();
            let arrays = array_conversion::compressed_batch_arrays(py, batch, logical_variant_count)?;
            let upload = backend
                .call_method1(
                    "transfer_compressed_batch",
                    (group, arrays.slab, arrays.metadata, compute_variant_count, generation, variant_start_index),
                )
                .map_err(PyJaxBackendError::Python)?;
            let columns = if resident_packed8
                && generation.is_some()
                && logical_variant_count == compute_variant_count
                && let Some(entry) = upload.getattr_opt("reservation").map_err(PyJaxBackendError::Python)?
                && !entry.is_none()
            {
                let columns = Arc::new(OnceLock::new());
                let owner = Bound::new(py, OutputColumnOwner { columns: Arc::clone(&columns) })
                    .map_err(PyJaxBackendError::Python)?;
                entry.setattr("output_columns", owner).map_err(PyJaxBackendError::Python)?;
                Some(columns)
            } else {
                None
            };
            Ok(JaxBatch { payload: upload.unbind(), statistics: BatchStatistics::Packed8(columns) })
        }
    }
}
