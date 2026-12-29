//! Python-free association backend contract.

use std::sync::{Arc, OnceLock};

/// Owned trait-major values with shape `traits x samples`.
#[derive(Debug, PartialEq)]
pub struct TraitMajorMatrix {
    pub values: Vec<f64>,
    pub trait_count: usize,
    pub sample_count: usize,
}

/// Owned sample-major covariate values with shape `samples x covariates`.
#[derive(Debug, PartialEq)]
pub struct SampleMajorCovariateMatrix {
    pub values: Vec<f64>,
    pub sample_count: usize,
    pub covariate_count: usize,
}

/// Genotype transfer support advertised by an association backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenotypeDeliveryCapability {
    /// Accept only dosage or packed8 values decoded on the host.
    HostOnly,
    /// Accept host-decoded values and zlib members stripped to raw DEFLATE.
    RawDeflatePacked8,
}

/// Per-group genotype transfer state prepared before chromosome execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GenotypeTransferPreparation {
    /// No compressed-transfer state is required.
    Host,
    /// Upload and retain sample selection for raw-DEFLATE packed8 batches.
    CompressedPacked8(g_genotype::CompressedPacked8Transfer),
}

/// Backend inputs shared by every chromosome in one phenotype group.
#[derive(Debug, PartialEq)]
pub struct GroupPreparationInput {
    pub phenotypes: TraitMajorMatrix,
    pub covariates: SampleMajorCovariateMatrix,
    pub genotype_transfer: GenotypeTransferPreparation,
}

/// Prepared chromosome state and null-logistic convergence policy input.
#[derive(Debug, PartialEq)]
pub struct PreparedChromosome<State> {
    pub state: State,
    pub null_logistic_converged: Option<Vec<bool>>,
}

/// Association values and optional device-produced packed8 summaries.
#[derive(Debug)]
pub struct MaterializedAssociationBatch {
    pub association: g_output::Regenie2StatisticBatch,
    pub genotype_statistics: MaterializedGenotypeStatistics,
}

/// Exactly one source of output-facing genotype statistics.
#[derive(Debug)]
pub enum MaterializedGenotypeStatistics {
    /// Statistics computed while decoding genotypes on the host.
    Ready(g_genotype_contracts::ChunkOutputStatistics),
    /// Exact packed8 integer summaries computed on the device.
    Packed8Raw {
        statistics: g_genotype::Packed8RawStatistics,
        /// Empty slot owned by this exact verified block and sample selection.
        output_columns: Option<Arc<OnceLock<g_output::NativeChunkHandle>>>,
    },
    /// Validated genotype columns for the same verified block and selection.
    /// Association results and the active trait selection always belong to the current run.
    Cached(g_output::NativeChunkHandle),
}

/// Chunk-oriented association compute implemented by the device runtime.
pub trait AssociationBackend: Send + Sync {
    type GroupState: Send;
    type ChromosomeState: Send + 'static;
    type TransferredInput: Send + 'static;
    type SharedSourceBatch: Send + 'static;
    type DeviceResult: Send + 'static;
    type Error: std::error::Error + Send + Sync + 'static;

    /// Return the genotype delivery modes supported by this backend instance.
    fn genotype_delivery_capability(&self) -> GenotypeDeliveryCapability;

    /// Accept host-decoded binary-trait dosages rounded to binary32 after imputation.
    fn supports_binary_dosage_storage(&self) -> bool {
        false
    }

    /// Accept prepared two-bit calls for an identity selection without a resident GPU cache.
    fn supports_prepared_hardcalls(&self) -> bool {
        false
    }

    /// Promise support for immutable compressed source batches for this backend's lifetime.
    fn supports_shared_source_batches(&self) -> bool {
        false
    }

    /// Decode a compressed batch with its full source sample count once.
    ///
    /// The returned owner retains the source geometry, pairs, and validation
    /// statuses until every selected consumer has drained. `None` denotes an
    /// unsupported operation; returning it after advertising support is an error.
    ///
    /// # Errors
    ///
    /// Returns an error when full-source compressed input cannot be transferred.
    fn prepare_shared_source(
        &self,
        _input: g_genotype::GenotypeBatch,
    ) -> Result<Option<Self::SharedSourceBatch>, Self::Error> {
        Ok(None)
    }

    /// Select one group's samples and prepare privately owned statistics.
    ///
    /// Source buffers must remain immutable and cannot be donated by consumers.
    /// `None` denotes an unsupported operation, as in `prepare_shared_source`.
    ///
    /// # Errors
    ///
    /// Returns an error when source geometry or the group selection is invalid.
    fn select_shared_source(
        &self,
        _group: &Self::GroupState,
        _source: &Self::SharedSourceBatch,
    ) -> Result<Option<Self::TransferredInput>, Self::Error> {
        Ok(None)
    }

    /// Release a source owner after all of its selected consumers have drained.
    fn release_shared_source(&self, source: Self::SharedSourceBatch) {
        drop(source);
    }

    /// Prepare reusable device state for one phenotype group.
    ///
    /// # Errors
    ///
    /// Returns an error when the phenotype or covariate data cannot be prepared.
    fn prepare_group(&self, input: GroupPreparationInput) -> Result<Self::GroupState, Self::Error>;

    /// Release group state after its final chromosome has been prepared.
    fn release_group(&self, group: Self::GroupState) {
        drop(group);
    }

    /// Prepare reusable state and null-logistic policy input for one chromosome.
    ///
    /// # Errors
    ///
    /// Returns an error when LOCO predictions are invalid or the chromosome
    /// state cannot be prepared.
    fn prepare_chromosome(
        &self,
        group: &Self::GroupState,
        predictions: g_input::ChromosomePredictionMatrix,
    ) -> Result<PreparedChromosome<Self::ChromosomeState>, Self::Error>;

    /// Release one chromosome state on the backend execution thread.
    ///
    /// Backends with thread- or runtime-affine reference management can
    /// override this hook. The scheduler calls it only after every submitted
    /// batch using the state has been materialized and received.
    fn release_chromosome(&self, chromosome: Self::ChromosomeState) {
        drop(chromosome);
    }

    /// Look up a decoded block before preparing the compressed host buffers.
    ///
    /// Only a verified source generation and the exact range, layout, device
    /// and group selection may reuse an input. A miss uses ordinary transfer.
    ///
    /// # Errors
    ///
    /// Returns an error when checking a resident input fails.
    fn reuse_compressed_batch(
        &self,
        _group: &Self::GroupState,
        _index_generation: u64,
        _variants: std::ops::Range<usize>,
        _compute_variant_count: usize,
        _slab_byte_count: usize,
    ) -> Result<Option<Self::TransferredInput>, Self::Error> {
        Ok(None)
    }

    /// Asynchronously transfer one validated genotype batch to the device.
    /// The delivery thread may call this concurrently with `compute_batch` and
    /// `materialize_batch` calls on the pipeline workers.
    ///
    /// # Errors
    ///
    /// Returns an error when the genotype batch cannot be transferred.
    fn transfer_batch(
        &self,
        group: &Self::GroupState,
        input: g_genotype::GenotypeBatch,
    ) -> Result<Self::TransferredInput, Self::Error>;

    /// Opt an ordinary transfer into early validation on the pipeline's upload worker.
    fn prefetch_uploads(&self, _input: &Self::TransferredInput) -> bool {
        false
    }

    /// Wait only for this input. The compute worker receives it exclusively after success.
    ///
    /// # Errors
    ///
    /// Returns an error if an asynchronous upload failed.
    fn wait_for_upload(&self, input: Self::TransferredInput) -> Result<Self::TransferredInput, Self::Error> {
        Ok(input)
    }

    /// Submit one transferred genotype batch and return an opaque device result.
    ///
    /// # Errors
    ///
    /// Returns an error when the genotype batch is invalid or device execution
    /// cannot be submitted.
    fn compute_batch(
        &self,
        chromosome: &Self::ChromosomeState,
        input: Self::TransferredInput,
    ) -> Result<Self::DeviceResult, Self::Error>;

    /// Select active traits, transfer one result to host, and retain only its
    /// logical variant rows.
    ///
    /// # Errors
    ///
    /// Returns an error when selection, conversion, or device-to-host transfer
    /// fails.
    fn materialize_batch(
        &self,
        result: Self::DeviceResult,
        active_trait_indices: Option<&[usize]>,
        logical_variant_count: usize,
    ) -> Result<MaterializedAssociationBatch, Self::Error>;
}
